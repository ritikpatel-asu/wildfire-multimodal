"""PyTorch Dataset for the synthetic (+ optional real eval) wildfire text classification data."""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.config import PROJECT_ROOT, load_config

LABELS: list[str] = load_config("nlp")["model"]["labels"]
LABEL_TO_ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {i: label for label, i in LABEL_TO_ID.items()}


class WildfireTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: PreTrainedTokenizerBase, max_length: int = 128):
        self.texts = df["text"].tolist()
        self.labels = [LABEL_TO_ID[label] for label in df["label"]]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_synthetic_split(split: str) -> pd.DataFrame:
    cfg = load_config("data")["text_synthetic"]
    path = PROJECT_ROOT / cfg["raw_dir"] / "synthetic_reddit_posts.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run `python src/etl/build_text_datasets.py` first")
    df = pd.read_parquet(path)
    return df[df["split"] == split].reset_index(drop=True)


def load_crisislex_eval() -> pd.DataFrame:
    """Real held-out evaluation set (CrisisLexT26 2012 Colorado wildfires), used only for
    domain-transfer sanity-checking in docs/experiments.md -- never for training."""
    cfg = load_config("data")["text_real_eval"]
    path = PROJECT_ROOT / cfg["raw_dir"] / "crisislex_wildfire_eval.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python src/etl/prepare_crisislex.py` first"
        )
    return pd.read_parquet(path)
