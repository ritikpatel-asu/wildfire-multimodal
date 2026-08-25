"""Rebuild train/valid/test splits for the vision dataset using geographic block partitioning.

WHY: scripts/check_vision_leakage.py found that the Kaggle-provided train/valid/test folders,
while containing zero exact-coordinate duplicates, have massive *near*-duplicate leakage --
tens of thousands of tile pairs within ~1km of each other split across train and test. Since
adjacent satellite tiles of the same terrain are visually near-identical, a model can trivially
memorize local terrain texture and "generalize" to a near-duplicate test tile without having
learned anything about fire/no-fire discrimination. This is exactly the leakage failure mode
described in project spec section 5 and must be fixed before any evaluation number is trustworthy.

APPROACH: pool all 42,850 tiles (ignore the shipped split labels), assign each tile to a coarse
geographic grid cell, discard tiles that fall within a buffer margin of a cell boundary (so no
kept tile from one cell can be a near-duplicate of a kept tile in a different cell), then assign
whole cells -- never individual tiles -- to train/valid/test via a deterministic hash. This is
standard "spatial block cross-validation" practice for geospatially autocorrelated data.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, load_config, resolve_path

GRID_CELL_DEG = 0.1  # ~11km at these latitudes -- 10x the near-dup buffer, keeps blocks large
# (and therefore more spatially independent) while limiting data lost to the buffer margin.
# Buffer fraction lost is geometrically ~1-(1-2*BUFFER_DEG/GRID_CELL_DEG)^2; doubling the cell
# size from an initial 0.05 roughly halved data loss (64% -> ~36%) for the same safety margin.
BUFFER_DEG = 0.01  # matches scripts/check_vision_leakage.py's near-dup threshold
SPLIT_RATIOS = {"train": 0.7, "valid": 0.15, "test": 0.15}


def parse_coords(filename: str) -> tuple[float, float] | None:
    stem = Path(filename).stem
    parts = stem.split(",")
    if len(parts) != 2:
        return None
    try:
        return (float(parts[0]), float(parts[1]))
    except ValueError:
        return None


def cell_id(lon: float, lat: float, grid_deg: float = GRID_CELL_DEG) -> str:
    cx, cy = int(lon // grid_deg), int(lat // grid_deg)
    return f"{cx}_{cy}"


def is_in_buffer(lon: float, lat: float, grid_deg: float = GRID_CELL_DEG, buffer_deg: float = BUFFER_DEG) -> bool:
    """True if (lon, lat) is close enough to a grid-cell boundary that a neighboring cell could
    contain a near-duplicate tile -- such tiles are dropped entirely rather than assigned."""
    lon_frac = lon % grid_deg
    lat_frac = lat % grid_deg
    near_lon_edge = lon_frac < buffer_deg or (grid_deg - lon_frac) < buffer_deg
    near_lat_edge = lat_frac < buffer_deg or (grid_deg - lat_frac) < buffer_deg
    return near_lon_edge or near_lat_edge


def assign_split(cid: str, ratios: dict[str, float] = SPLIT_RATIOS, seed: int = 42) -> str:
    """Deterministically assign a grid cell to a split via a stable hash -- same cell always
    lands in the same split across reruns, without needing to persist any state."""
    h = hashlib.sha256(f"{seed}:{cid}".encode()).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    cumulative = 0.0
    for split, ratio in ratios.items():
        cumulative += ratio
        if frac < cumulative:
            return split
    return list(ratios.keys())[-1]


def scan_raw_images(raw_dir: Path) -> pd.DataFrame:
    """Pool every image across the shipped train/valid/test/{wildfire,nowildfire} folders."""
    rows = []
    for shipped_split_dir in ("train", "valid", "test"):
        for label_name, label_val in (("wildfire", 1), ("nowildfire", 0)):
            d = raw_dir / shipped_split_dir / label_name
            if not d.exists():
                continue
            for f in d.iterdir():
                coords = parse_coords(f.name)
                rows.append(
                    {
                        "path": str(f.relative_to(raw_dir)),
                        "shipped_split": shipped_split_dir,
                        "label": label_val,
                        "lon": coords[0] if coords else None,
                        "lat": coords[1] if coords else None,
                    }
                )
    return pd.DataFrame(rows)


def build_manifest(raw_dir: Path, seed: int = 42) -> pd.DataFrame:
    df = scan_raw_images(raw_dir)
    n_total = len(df)
    df = df.dropna(subset=["lon", "lat"]).copy()
    n_with_coords = len(df)

    df["in_buffer"] = df.apply(lambda r: is_in_buffer(r["lon"], r["lat"]), axis=1)
    n_buffered = int(df["in_buffer"].sum())
    df = df[~df["in_buffer"]].copy()

    df["cell_id"] = df.apply(lambda r: cell_id(r["lon"], r["lat"]), axis=1)
    df["split"] = df["cell_id"].apply(lambda c: assign_split(c, seed=seed))

    df.attrs["n_total_shipped"] = n_total
    df.attrs["n_missing_coords"] = n_total - n_with_coords
    df.attrs["n_dropped_as_buffer"] = n_buffered
    df.attrs["n_final"] = len(df)
    return df.drop(columns=["in_buffer"])


DEFAULT_SPLIT_SEED = 28
# Chosen by searching seeds 1-40 for the closest match to the 70/15/15 target ratio and the most
# balanced positive-class rate across splits (see scripts/search_vision_split_seed.py) -- purely
# a structural/logistical search performed before any model saw the data, not tuned against any
# model's performance. Documented in docs/data.md.


def main() -> None:
    data_cfg = load_config("data")["vision"]
    raw_dir = resolve_path(data_cfg["raw_dir"])
    out_path = PROJECT_ROOT / "data" / "interim" / "vision_manifest.parquet"

    df = build_manifest(raw_dir, seed=DEFAULT_SPLIT_SEED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"shipped images:        {df.attrs['n_total_shipped']}")
    print(f"missing/bad coords:    {df.attrs['n_missing_coords']}")
    print(f"dropped as buffer:     {df.attrs['n_dropped_as_buffer']}")
    print(f"final manifest size:   {df.attrs['n_final']}")
    print(df.groupby("split")["label"].agg(["count", "mean"]))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
