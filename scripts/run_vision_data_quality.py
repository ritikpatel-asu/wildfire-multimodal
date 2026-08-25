"""Run corruption + exact-duplicate checks across the full vision manifest and write a JSON report.

Run: .venv/Scripts/python.exe scripts/run_vision_data_quality.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.data.quality import check_image_file, find_exact_duplicates

MANIFEST_PATH = PROJECT_ROOT / "data" / "interim" / "vision_manifest.parquet"
REPORT_PATH = PROJECT_ROOT / "data" / "interim" / "vision_data_quality_report.json"


def main() -> None:
    df = pd.read_parquet(MANIFEST_PATH)
    raw_dir = resolve_path(load_config("data")["vision"]["raw_dir"])
    paths = [raw_dir / p for p in df["path"]]

    corrupted = []
    dims = set()
    for p in tqdm(paths, desc="checking image integrity"):
        result = check_image_file(p)
        result["path"] = str(p.relative_to(raw_dir))  # relative, to match the manifest's path column
        if result["corrupted"]:
            corrupted.append(result)
        else:
            dims.add((result["width"], result["height"]))

    dup_groups = find_exact_duplicates(paths)
    n_duplicate_files = sum(len(v) for v in dup_groups.values())

    report = {
        "n_images_checked": len(paths),
        "n_corrupted": len(corrupted),
        "corrupted_paths_full": [c["path"] for c in corrupted],
        "corrupted_examples": corrupted[:10],
        "distinct_image_dimensions": sorted(str(d) for d in dims),
        "n_exact_duplicate_groups": len(dup_groups),
        "n_files_involved_in_duplicates": n_duplicate_files,
        "duplicate_group_examples": dict(list(dup_groups.items())[:5]),
        "class_balance_by_split": df.groupby("split")["label"].agg(["count", "mean"]).to_dict(),
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k not in ("corrupted_examples", "duplicate_group_examples")}
    print(json.dumps(summary, indent=2))
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
