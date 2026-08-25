"""Train a ResNet classifier on the leakage-safe wildfire tile splits, with MLflow tracking.

Usage:
    .venv/Scripts/python.exe -m src.vision.train --architecture resnet18
    .venv/Scripts/python.exe -m src.vision.train --architecture resnet50
"""

from __future__ import annotations

import json
import time

import mlflow
import numpy as np
import torch
import typer
from torch import nn
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, get_mlflow_tracking_uri, load_config
from src.evaluation.metrics import binary_classification_metrics
from src.vision.dataset import WildfireTileDataset
from src.vision.model import build_model, count_trainable_params, get_device, set_backbone_trainable

app = typer.Typer()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    metrics = binary_classification_metrics(labels, probs)
    return metrics, probs, labels


def train_one_architecture(architecture: str, epochs_override: int | None = None) -> dict:
    vision_cfg = load_config("vision")
    train_cfg = vision_cfg["train"]
    model_cfg = vision_cfg["model"]
    aug_cfg = vision_cfg["augmentation"]

    device = get_device()
    epochs = epochs_override or train_cfg["epochs"]

    train_ds = WildfireTileDataset(
        "train", image_size=train_cfg["image_size"], train_aug=True, aug_cfg=aug_cfg
    )
    val_ds = WildfireTileDataset("valid", image_size=train_cfg["image_size"], train_aug=False)
    test_ds = WildfireTileDataset("test", image_size=train_cfg["image_size"], train_aug=False)

    quality_report_path = PROJECT_ROOT / "data" / "interim" / "vision_data_quality_report.json"
    if quality_report_path.exists():
        report = json.loads(quality_report_path.read_text(encoding="utf-8"))
        corrupted_paths = set(report.get("corrupted_paths_full", []))
        for ds in (train_ds, val_ds, test_ds):
            ds.exclude_corrupted(corrupted_paths)

    # persistent_workers avoids PyTorch respawning DataLoader worker processes every epoch --
    # on Windows (spawn-based multiprocessing, no fork) that respawn reimports torch/torchvision
    # in each worker and was observed to dominate wall-clock time over actual GPU compute.
    num_workers = train_cfg["num_workers"]
    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"], shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True, persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg["batch_size"], shuffle=False,
        num_workers=num_workers, persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds, batch_size=train_cfg["batch_size"], shuffle=False,
        num_workers=num_workers, persistent_workers=persistent,
    )

    model = build_model(architecture, num_classes=model_cfg["num_classes"], pretrained=model_cfg["pretrained"])
    model.to(device)

    counts = train_ds.class_counts()
    n0, n1 = counts.get(0, 1), counts.get(1, 1)
    class_weights = torch.tensor([1.0 / n0, 1.0 / n1], dtype=torch.float32)
    class_weights = class_weights / class_weights.sum() * 2
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["mixed_precision"] and device.type == "cuda")

    checkpoint_dir = PROJECT_ROOT / vision_cfg["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"{architecture}_best.pt"

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    mlflow.set_experiment(vision_cfg["mlflow_experiment"])

    best_val_roc_auc = -1.0
    epochs_without_improvement = 0
    history = []

    with mlflow.start_run(run_name=f"{architecture}_{int(time.time())}"):
        mlflow.log_params(
            {
                "architecture": architecture,
                "epochs": epochs,
                "batch_size": train_cfg["batch_size"],
                "lr": train_cfg["lr"],
                "image_size": train_cfg["image_size"],
                "freeze_backbone_epochs": model_cfg["freeze_backbone_epochs"],
                "train_size": len(train_ds),
                "val_size": len(val_ds),
                "test_size": len(test_ds),
                "trainable_params_initial": count_trainable_params(model),
            }
        )

        for epoch in range(epochs):
            set_backbone_trainable(model, trainable=epoch >= model_cfg["freeze_backbone_epochs"])
            model.train()
            running_loss = 0.0
            n_batches = 0
            epoch_start = time.time()

            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item()
                n_batches += 1

            scheduler.step()
            train_loss = running_loss / max(1, n_batches)
            val_metrics, _, _ = evaluate(model, val_loader, device)
            epoch_time = time.time() - epoch_start

            print(
                f"[{architecture}] epoch {epoch+1}/{epochs} "
                f"train_loss={train_loss:.4f} val_roc_auc={val_metrics['roc_auc']:.4f} "
                f"val_f1={val_metrics['f1']:.4f} ({epoch_time:.1f}s)"
            )
            epoch_metrics = {"train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
            mlflow.log_metrics(epoch_metrics, step=epoch)
            history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

            if val_metrics["roc_auc"] > best_val_roc_auc:
                best_val_roc_auc = val_metrics["roc_auc"]
                epochs_without_improvement = 0
                torch.save(model.state_dict(), best_path)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= train_cfg["early_stopping_patience"]:
                    print(f"early stopping at epoch {epoch+1}")
                    break

        model.load_state_dict(torch.load(best_path, weights_only=True))
        test_metrics, test_probs, test_labels = evaluate(model, test_loader, device)
        print(f"[{architecture}] TEST metrics: {test_metrics}")
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifact(str(best_path))

        np.savez(
            checkpoint_dir / f"{architecture}_test_predictions.npz",
            probs=test_probs, labels=test_labels,
            paths=test_ds.df["path"].values,
        )

    return {
        "architecture": architecture,
        "best_val_roc_auc": best_val_roc_auc,
        "test_metrics": test_metrics,
        "history": history,
    }


@app.command()
def main(architecture: str = "resnet18", epochs: int = typer.Option(None)):
    result = train_one_architecture(architecture, epochs_override=epochs)
    print(result["test_metrics"])


if __name__ == "__main__":
    app()
