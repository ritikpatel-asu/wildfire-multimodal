"""Fine-tune DistilBERT for wildfire-relevance/context text classification, with MLflow tracking.

Usage:
    .venv/Scripts/python.exe -m src.nlp.train
"""

from __future__ import annotations

import time

import mlflow
import numpy as np
import torch
import typer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.config import PROJECT_ROOT, get_mlflow_tracking_uri, load_config
from src.nlp.dataset import ID_TO_LABEL, WildfireTextDataset, load_synthetic_split
from src.nlp.model import build_model, build_tokenizer
from src.vision.model import get_device  # architecture-agnostic device helper

app = typer.Typer()


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(batch["labels"].cpu().numpy())
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    return {
        "loss": total_loss / len(loader),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "accuracy": float((preds == labels).mean()),
    }, preds, labels


def main(epochs: int = typer.Option(None)) -> dict:
    cfg = load_config("nlp")
    train_cfg = cfg["train"]
    epochs = epochs or train_cfg["epochs"]
    device = get_device()

    tokenizer = build_tokenizer()
    model = build_model().to(device)

    train_df = load_synthetic_split("train")
    val_df = load_synthetic_split("valid")
    test_df = load_synthetic_split("test")

    train_ds = WildfireTextDataset(train_df, tokenizer, max_length=train_cfg["max_length"])
    val_ds = WildfireTextDataset(val_df, tokenizer, max_length=train_cfg["max_length"])
    test_ds = WildfireTextDataset(test_df, tokenizer, max_length=train_cfg["max_length"])

    bs, nw = train_cfg["batch_size"], train_cfg["num_workers"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * train_cfg["warmup_ratio"]), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["mixed_precision"] and device.type == "cuda")

    checkpoint_dir = PROJECT_ROOT / cfg["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "distilbert_best.pt"

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    mlflow.set_experiment(cfg["mlflow_experiment"])

    best_macro_f1 = -1.0
    patience_counter = 0

    with mlflow.start_run(run_name=f"distilbert_{int(time.time())}"):
        mlflow.log_params(
            {
                "architecture": cfg["model"]["architecture"],
                "epochs": epochs,
                "batch_size": train_cfg["batch_size"],
                "lr": train_cfg["lr"],
                "max_length": train_cfg["max_length"],
                "train_size": len(train_ds),
                "val_size": len(val_ds),
                "test_size": len(test_ds),
            }
        )

        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            epoch_start = time.time()
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    outputs = model(**batch)
                    loss = outputs.loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running_loss += loss.item()

            train_loss = running_loss / len(train_loader)
            val_metrics, _, _ = evaluate(model, val_loader, device)
            print(
                f"epoch {epoch+1}/{epochs} train_loss={train_loss:.4f} "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} ({time.time()-epoch_start:.1f}s)"
            )
            epoch_metrics = {"train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
            mlflow.log_metrics(epoch_metrics, step=epoch)

            if val_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = val_metrics["macro_f1"]
                patience_counter = 0
                model.save_pretrained(best_path)
                tokenizer.save_pretrained(best_path)
            else:
                patience_counter += 1
                if patience_counter >= 2:
                    print(f"early stopping at epoch {epoch+1}")
                    break

        model = model.from_pretrained(best_path).to(device)
        test_metrics, test_preds, test_labels = evaluate(model, test_loader, device)
        print(f"TEST metrics: {test_metrics}")
        target_names = [ID_TO_LABEL[i] for i in range(len(ID_TO_LABEL))]
        print(classification_report(test_labels, test_preds, target_names=target_names))
        cm = confusion_matrix(test_labels, test_preds)
        np.save(checkpoint_dir / "distilbert_confusion_matrix.npy", cm)

        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        np.savez(
            checkpoint_dir / "distilbert_test_predictions.npz",
            preds=test_preds, labels=test_labels, texts=test_df["text"].values, subtypes=test_df["subtype"].values,
        )

    return {"best_val_macro_f1": best_macro_f1, "test_metrics": test_metrics}


if __name__ == "__main__":
    typer.run(main)
