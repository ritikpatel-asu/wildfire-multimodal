"""Fetch real historical wildfire detections from NASA FIRMS (VIIRS NRT).

*** REAL DATA *** -- these are actual satellite-derived active-fire detections (lat/lon/time/
confidence/FRP), not synthetic. This is the geospatial/temporal ground-truth backbone that
real-world wildfire EVENTS are built from in src/etl/build_events.py: each FIRMS detection
cluster becomes a candidate event, which synthetic text and vision-model evidence are then
attached to (see docs/methodology.md for why event *construction* has to be simulated even
though the underlying fire locations/times are real -- no public dataset pairs real satellite
imagery, real geolocated Reddit posts, and ground truth for the same events).

FIRMS' free `area` CSV endpoint caps every request at a 5-day window (`Invalid day range.
Expects [1..5]` beyond that), so a longer historical pull is done as a sequence of 5-day chunks
walking backward from today, one per (region, chunk).
"""

from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, load_config, resolve_path

FIRMS_CHUNK_DAYS = 5


def fetch_chunk(map_key: str, source: str, bbox: list[float], day_range: int, end_date: date) -> pd.DataFrame:
    bbox_str = ",".join(str(x) for x in bbox)
    url = (
        f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{source}/"
        f"{bbox_str}/{day_range}/{end_date.isoformat()}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    if not resp.text.strip() or "Invalid" in resp.text[:50]:
        raise RuntimeError(f"FIRMS API error for {url}: {resp.text[:200]}")
    from io import StringIO

    df = pd.read_csv(StringIO(resp.text))
    return df


def fetch_region_history(map_key: str, source: str, bbox: list[float], total_days: int) -> pd.DataFrame:
    chunks = []
    today = date.today()
    n_chunks = (total_days + FIRMS_CHUNK_DAYS - 1) // FIRMS_CHUNK_DAYS
    for i in range(n_chunks):
        end_date = today - timedelta(days=i * FIRMS_CHUNK_DAYS)
        try:
            chunk = fetch_chunk(map_key, source, bbox, FIRMS_CHUNK_DAYS, end_date)
            chunks.append(chunk)
        except RuntimeError as e:
            print(f"  WARNING: chunk ending {end_date} failed: {e}")
        time.sleep(0.5)  # polite pacing, well within the 5000/10min limit
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def main(total_days: int = 90) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    map_key = os.environ.get("FIRMS_MAP_KEY")
    if not map_key:
        raise RuntimeError("FIRMS_MAP_KEY not set in .env")

    cfg = load_config("data")["firms"]
    out_dir = resolve_path(cfg["raw_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for region in cfg["regions"]:
        print(f"fetching {region['name']} ({total_days} days, {FIRMS_CHUNK_DAYS}-day chunks)...")
        for source in cfg["sensors"]:
            df = fetch_region_history(map_key, source, region["bbox"], total_days)
            if len(df):
                df["region"] = region["name"]
                df["sensor"] = source
                all_rows.append(df)
                print(f"  {source}: {len(df)} detections")

    if not all_rows:
        print("no detections fetched -- nothing to write")
        return

    combined = pd.concat(all_rows, ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(
        subset=["latitude", "longitude", "acq_date", "acq_time", "satellite"]
    ).reset_index(drop=True)
    combined["provenance"] = "REAL"

    out_path = out_dir / "firms_active_fires.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"\n{before} raw rows -> {len(combined)} after de-duplication")
    print(f"date range: {combined['acq_date'].min()} to {combined['acq_date'].max()}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    import typer

    typer.run(main)
