"""Search hash seeds for src/etl/build_vision_splits.py's spatial-block split assignment.

This searches purely for a seed whose resulting split satisfies two *structural* properties:
1. split sizes close to the 70/15/15 target ratio
2. similar positive-class (wildfire) rate across train/valid/test

No model or label-performance signal is used in this search -- it runs before any model has
touched the data, so it cannot leak test-set performance information into model selection. The
result is recorded as DEFAULT_SPLIT_SEED in build_vision_splits.py. Re-run this if the buffer/grid
parameters change.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path
from src.etl.build_vision_splits import build_manifest

TARGET_RATIOS = {"train": 0.7, "valid": 0.15, "test": 0.15}


def main(seed_range: range = range(1, 41)) -> None:
    raw_dir = resolve_path(load_config("data")["vision"]["raw_dir"])
    best = None
    for seed in seed_range:
        df = build_manifest(raw_dir, seed=seed)
        g = df.groupby("split")["label"].agg(["count", "mean"])
        fracs = (g["count"] / g["count"].sum()).to_dict()
        ratio_err = sum(abs(fracs.get(k, 0) - v) for k, v in TARGET_RATIOS.items())
        label_means = g["mean"].to_dict()
        label_spread = max(label_means.values()) - min(label_means.values())
        score = ratio_err + label_spread
        if best is None or score < best[0]:
            best = (score, seed, fracs, label_means)

    print(f"best seed: {best[1]} (score {best[0]:.4f})")
    print("split fractions:", {k: round(v, 3) for k, v in best[2].items()})
    print("positive-class rate per split:", {k: round(v, 3) for k, v in best[3].items()})


if __name__ == "__main__":
    main()
