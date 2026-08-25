"""Cluster raw FIRMS pixel-level detections into discrete wildfire EVENTS.

A single real wildfire produces many individual VIIRS hotspot detections (one 375m pixel per
satellite overpass per day it's still burning) -- 75k+ raw points is not 75k wildfires. This
clusters spatiotemporally-adjacent detections into events using DBSCAN with a haversine metric
(spatial) plus a temporal-gap re-split pass, so a fire that flares up, dies down, and reignites
weeks later in the same location becomes two events, not one.

Output event centroids/timestamps are REAL (derived directly from real FIRMS detections). The
corroborating text/vision evidence attached to each event in later pipeline stages is where
SYNTHETIC and SIMULATED data enters -- kept strictly separate and labeled, see docs/data.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, load_config, resolve_path

EARTH_RADIUS_KM = 6371.0088
SPATIAL_EPS_KM = 5.0
MIN_SAMPLES = 4
TEMPORAL_GAP_DAYS = 7  # a re-detection after this many quiet days is treated as a new event


def spatial_cluster(df: pd.DataFrame) -> pd.DataFrame:
    coords_rad = np.radians(df[["latitude", "longitude"]].values)
    eps_rad = SPATIAL_EPS_KM / EARTH_RADIUS_KM
    db = DBSCAN(eps=eps_rad, min_samples=MIN_SAMPLES, metric="haversine", algorithm="ball_tree")
    labels = db.fit_predict(coords_rad)
    df = df.copy()
    df["spatial_cluster"] = labels
    return df


def _sub_event_ids_for_group(dates: pd.Series) -> pd.Series:
    """Within one spatial cluster, assign a sub-event id whenever the gap between consecutive
    detection dates exceeds TEMPORAL_GAP_DAYS. Returns a Series aligned to `dates`' original index."""
    sorted_dates = dates.sort_values()
    gaps = sorted_dates.diff().dt.days.fillna(0)
    sub_event = (gaps > TEMPORAL_GAP_DAYS).cumsum()
    return sub_event.reindex(dates.index)


EVENT_COLUMNS = [
    "event_id", "latitude", "longitude", "event_start", "event_end", "n_detections",
    "max_frp", "mean_frp", "region", "duration_days", "provenance",
]


def build_events(raw_detections: pd.DataFrame) -> pd.DataFrame:
    df = raw_detections.copy()
    df = df[df["confidence"].astype(str).str.lower() != "l"]  # drop low-confidence detections
    if df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    df = spatial_cluster(df)
    df = df[df["spatial_cluster"] != -1]  # -1 = DBSCAN noise (isolated single-pixel blips)
    if df.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    df["acq_datetime"] = pd.to_datetime(df["acq_date"]) + pd.to_timedelta(
        df["acq_time"].astype(int).astype(str).str.zfill(4).str[:2].astype(int), unit="h"
    ) + pd.to_timedelta(
        df["acq_time"].astype(int).astype(str).str.zfill(4).str[2:].astype(int), unit="m"
    )

    sub_event_parts = [
        _sub_event_ids_for_group(dates)
        for _, dates in df.groupby("spatial_cluster")["acq_datetime"]
    ]
    df["sub_event"] = pd.concat(sub_event_parts).reindex(df.index)
    df["event_key"] = df["spatial_cluster"].astype(str) + "_" + df["sub_event"].astype(str) + "_" + df["region"]

    events = (
        df.groupby("event_key")
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            event_start=("acq_datetime", "min"),
            event_end=("acq_datetime", "max"),
            n_detections=("acq_datetime", "count"),
            max_frp=("frp", "max"),
            mean_frp=("frp", "mean"),
            region=("region", "first"),
        )
        .reset_index(drop=True)
    )
    events = events[events["n_detections"] >= MIN_SAMPLES].reset_index(drop=True)
    events["event_id"] = ["firms_evt_" + f"{i:05d}" for i in range(len(events))]
    events["duration_days"] = (events["event_end"] - events["event_start"]).dt.total_seconds() / 86400
    events["provenance"] = "REAL"
    return events


def main() -> None:
    cfg = load_config("data")["firms"]
    raw_path = resolve_path(cfg["raw_dir"]) / "firms_active_fires.parquet"
    raw = pd.read_parquet(raw_path)

    events = build_events(raw)

    out_path = PROJECT_ROOT / "data" / "interim" / "firms_events.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out_path, index=False)

    print(f"{len(raw)} raw detections -> {len(events)} clustered events")
    print(f"events per region:\n{events['region'].value_counts()}")
    print(f"duration stats (days):\n{events['duration_days'].describe()}")
    print(f"detections per event stats:\n{events['n_detections'].describe()}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
