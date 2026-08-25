"""PyTorch Dataset for the geographically-blocked wildfire tile manifest.

Reads data/interim/vision_manifest.parquet (produced by src/etl/build_vision_splits.py) rather
than the shipped Kaggle folder structure directly, so every consumer automatically gets the
leakage-safe splits.
"""

from __future__ import annotations

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import PROJECT_ROOT, load_config, resolve_path

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int, train: bool, aug_cfg: dict | None = None) -> transforms.Compose:
    aug_cfg = aug_cfg or {}
    ops: list = [transforms.Resize((image_size, image_size))]
    if train:
        if aug_cfg.get("horizontal_flip", True):
            ops.append(transforms.RandomHorizontalFlip())
        if aug_cfg.get("vertical_flip", False):
            ops.append(transforms.RandomVerticalFlip())
        rot = aug_cfg.get("rotation_degrees", 0)
        if rot:
            ops.append(transforms.RandomRotation(rot))
        cj = aug_cfg.get("color_jitter", 0)
        if cj:
            ops.append(transforms.ColorJitter(brightness=cj, contrast=cj, saturation=cj))
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


class WildfireTileDataset(Dataset):
    """One row per (path, label, split) from the leakage-audited manifest."""

    def __init__(self, split: str, image_size: int = 224, train_aug: bool = False, aug_cfg: dict | None = None):
        manifest_path = PROJECT_ROOT / "data" / "interim" / "vision_manifest.parquet"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found -- run `python src/etl/build_vision_splits.py` first"
            )
        df = pd.read_parquet(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"no rows found for split={split!r} in {manifest_path}")

        raw_dir = resolve_path(load_config("data")["vision"]["raw_dir"])
        self.raw_dir = raw_dir
        self.transform = build_transforms(image_size, train=train_aug, aug_cfg=aug_cfg)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # Corrupted files should be excluded up front via scripts/run_vision_data_quality.py +
        # exclude_corrupted() below; this fallback only guards against anything that slips
        # through, so a single bad file degrades to "resample a neighbor" rather than crashing
        # a multi-hour training run.
        for attempt in range(5):
            row = self.df.iloc[(idx + attempt) % len(self.df)]
            img_path = self.raw_dir / row["path"]
            try:
                with Image.open(img_path) as img:
                    img = img.convert("RGB")
                return self.transform(img), int(row["label"])
            except (UnidentifiedImageError, OSError) as e:
                print(f"WARNING: skipping corrupted image {img_path}: {e}")
                continue
        raise RuntimeError(f"5 consecutive corrupted images starting at index {idx}")

    def exclude_corrupted(self, corrupted_paths: set[str]) -> None:
        """Drop rows whose path is in `corrupted_paths` (relative to raw_dir), e.g. from
        data/interim/vision_data_quality_report.json."""
        before = len(self.df)
        self.df = self.df[~self.df["path"].isin(corrupted_paths)].reset_index(drop=True)
        removed = before - len(self.df)
        if removed:
            print(f"excluded {removed} corrupted image(s) from this split")

    def class_counts(self) -> dict[int, int]:
        return self.df["label"].value_counts().to_dict()
