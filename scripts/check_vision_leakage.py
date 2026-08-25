"""Data-leakage audit for the Kaggle wildfire-prediction satellite tile dataset.

The dataset ships with its own train/valid/test split. Section 5 of the project spec requires
explicitly checking whether images from the same geographic event leak across splits before
trusting those splits for model evaluation. Tile filenames encode "{lon},{lat}.jpg", so this is
checkable directly without any image hashing.

Run: .venv/Scripts/python.exe scripts/check_vision_leakage.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT

VISION_RAW = PROJECT_ROOT / "data" / "raw" / "vision"
REPORT_PATH = PROJECT_ROOT / "data" / "interim" / "vision_leakage_report.json"

# adjacent Kaggle export tiles are ~0.005-0.01 deg apart in this dataset; treat anything within
# this threshold as "spatially near" for the near-duplicate check (roughly ~500m at these latitudes)
NEAR_DUP_DEG_THRESHOLD = 0.01


def parse_coords(filename: str) -> tuple[float, float] | None:
    stem = Path(filename).stem
    parts = stem.split(",")
    if len(parts) != 2:
        return None
    try:
        lon, lat = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    return (lon, lat)


def collect(split: str) -> dict[str, list[tuple[float, float]]]:
    result: dict[str, list[tuple[float, float]]] = {}
    for cls in ("wildfire", "nowildfire"):
        d = VISION_RAW / split / cls
        coords = []
        if d.exists():
            for f in d.iterdir():
                c = parse_coords(f.name)
                if c:
                    coords.append(c)
        result[cls] = coords
    return result


def main() -> None:
    splits = {s: collect(s) for s in ("train", "valid", "test")}

    report: dict = {"exact_duplicate_coords_across_splits": {}, "near_duplicate_pairs_count": {}}

    # 1. exact coordinate duplicates across splits (same tile appearing in >1 split)
    split_coord_sets = {
        s: set(c for cls_coords in splits[s].values() for c in cls_coords) for s in splits
    }
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    for a, b in pairs:
        overlap = split_coord_sets[a] & split_coord_sets[b]
        report["exact_duplicate_coords_across_splits"][f"{a}_vs_{b}"] = len(overlap)

    # 2. near-duplicate spatial proximity across splits (coarse grid-bucket approach, O(n) not O(n^2))
    def bucket(coords: set[tuple[float, float]]) -> dict[tuple[int, int], list[tuple[float, float]]]:
        buckets = defaultdict(list)
        for lon, lat in coords:
            key = (round(lon / NEAR_DUP_DEG_THRESHOLD), round(lat / NEAR_DUP_DEG_THRESHOLD))
            buckets[key].append((lon, lat))
        return buckets

    for a, b in pairs:
        buckets_a = bucket(split_coord_sets[a])
        buckets_b = bucket(split_coord_sets[b])
        near_count = 0
        for key in buckets_a:
            neighbor_keys = [
                (key[0] + dx, key[1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            ]
            for nk in neighbor_keys:
                if nk in buckets_b:
                    near_count += len(buckets_a[key]) * len(buckets_b[nk])
        report["near_duplicate_pairs_count"][f"{a}_vs_{b}"] = near_count

    report["split_sizes"] = {
        s: {cls: len(coords) for cls, coords in splits[s].items()} for s in splits
    }
    report["missing_or_unparseable_coord_filenames"] = sum(
        1
        for s in splits
        for cls in ("wildfire", "nowildfire")
        for f in (VISION_RAW / s / cls).iterdir()
        if (VISION_RAW / s / cls).exists() and parse_coords(f.name) is None
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
