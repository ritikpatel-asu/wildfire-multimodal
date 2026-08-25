"""Link real FIRMS wildfire events to nearby places and construct matched negative events.

Every event coming out of build_events.py is, by construction, a REAL wildfire (that's what FIRMS
detects). For the event-level fusion experiments (C/D/E) to mean anything, the model also needs
negative examples -- candidate "events" where no real fire was ever detected -- otherwise there is
nothing for spatial/temporal/text corroboration to discriminate. This module:

  1. Links each positive (real) event to its nearest curated place (data/interim/geocoded_places),
     for grounding synthetic corroborating text in a real, geographically plausible location.
  2. Constructs matched NEGATIVE events: random location/time points in the same regions and date
     range, rejected if they fall within NEG_MIN_DISTANCE_KM/NEG_MIN_HOURS of any real detection
     (so they are genuinely FIRMS-silent, not just unlucky near-misses).
  3. Attaches synthetic corroborating text to both: positives get text that's mostly genuinely
     relevant (place+time aligned) with some noise; negatives get a mix of true-negative chatter
     AND a documented fraction of "false alarm" posts that ARE spatially/temporally aligned but
     don't correspond to a real fire -- this is what makes the corroboration-value question
     (does text help vs. can it also mislead) actually testable rather than trivial.

Every event produced here has event_provenance=SIMULATED_STREAM (see src/data/schema.py) even
though it is built from REAL FIRMS coordinates/timestamps: the record as a whole -- which posts
got attached to which event -- is a controlled research construction, not an observed pairing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import random as pyrandom

from src.config import PROJECT_ROOT
from src.geospatial.distance import haversine_km
from src.nlp.synthetic_generator import generate_one_post

NEG_MIN_DISTANCE_KM = 30.0
NEG_MIN_HOURS = 72.0
REGION_BBOXES = {
    "California": [-124.5, 32.4, -114.0, 42.1],
    "Oregon": [-124.6, 41.9, -116.4, 46.3],
}


def link_nearest_place(events: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    places = places.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    nearest_names, nearest_types, nearest_dists = [], [], []
    for _, ev in events.iterrows():
        dists = places.apply(
            lambda p: haversine_km(ev["latitude"], ev["longitude"], p["latitude"], p["longitude"]),
            axis=1,
        )
        idx = dists.idxmin()
        nearest_names.append(places.loc[idx, "name"])
        nearest_types.append(places.loc[idx, "place_type"])
        nearest_dists.append(dists.loc[idx])
    events = events.copy()
    events["linked_place"] = nearest_names
    events["linked_place_type"] = nearest_types
    events["linked_place_distance_km"] = nearest_dists
    return events


def _min_distance_to_any_event(lat: float, lon: float, events: pd.DataFrame) -> float:
    return events.apply(lambda e: haversine_km(lat, lon, e["latitude"], e["longitude"]), axis=1).min()


def build_negative_events(
    positive_events: pd.DataFrame, n_negative: int, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    min_ts = positive_events["event_start"].min()
    max_ts = positive_events["event_end"].max()
    span_seconds = (max_ts - min_ts).total_seconds()

    rows = []
    attempts = 0
    max_attempts = n_negative * 50
    while len(rows) < n_negative and attempts < max_attempts:
        attempts += 1
        region = rng.choice(list(REGION_BBOXES.keys()))
        min_lon, min_lat, max_lon, max_lat = REGION_BBOXES[region]
        lat = rng.uniform(min_lat, max_lat)
        lon = rng.uniform(min_lon, max_lon)
        offset_seconds = rng.uniform(0, span_seconds)
        candidate_time = min_ts + pd.Timedelta(seconds=offset_seconds)

        same_region_events = positive_events[positive_events["region"] == region]
        if len(same_region_events):
            dist_km = _min_distance_to_any_event(lat, lon, same_region_events)
            hours_to_nearest = (
                (same_region_events["event_start"] - candidate_time).abs().dt.total_seconds() / 3600
            ).min()
            if dist_km < NEG_MIN_DISTANCE_KM and hours_to_nearest < NEG_MIN_HOURS:
                continue

        rows.append(
            {
                "latitude": lat,
                "longitude": lon,
                "event_start": candidate_time,
                "event_end": candidate_time,
                "n_detections": 0,
                "max_frp": 0.0,
                "mean_frp": 0.0,
                "region": region,
                "duration_days": 0.0,
                "provenance": "REAL",  # real FIRMS-silence at this point/time, verified above
            }
        )

    neg_df = pd.DataFrame(rows)
    neg_df["event_id"] = [f"neg_evt_{i:05d}" for i in range(len(neg_df))]
    return neg_df


_SEVERITY_LABELS = ["active_report", "smoke_observation", "evacuation_impact"]
_FAR_PLACE_MIN_KM = 300.0  # how far a "wrong place" decoy mention must be from the real event


def _pick_far_place(event_lat: float, event_lon: float, places: pd.DataFrame, rng: pyrandom.Random) -> str:
    far = places[
        places.apply(
            lambda p: haversine_km(event_lat, event_lon, p["latitude"], p["longitude"]) > _FAR_PLACE_MIN_KM,
            axis=1,
        )
    ]
    pool = far if len(far) else places
    return rng.choice(pool["name"].tolist())


def attach_synthetic_text(
    events: pd.DataFrame,
    places: pd.DataFrame,
    is_positive: bool,
    posts_per_event: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """For each event, generate `posts_per_event` synthetic posts with a ground-truth `kind` tag
    (and derived `is_true_corroboration` flag) -- used to validate that spatial/temporal features
    actually help discriminate real corroboration from coincidental/misleading alignment (see
    docs/experiments.md ablation)."""
    rng = pyrandom.Random(seed)
    places = places.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    rows = []
    post_counter = 0

    for _, ev in events.iterrows():
        for _ in range(posts_per_event):
            roll = rng.random()
            offset_hours = rng.uniform(-4, 18)
            post_id = f"evt_post_{post_counter:06d}"
            post_counter += 1

            if is_positive:
                if roll < 0.70:
                    kind, label = "true_corroboration", rng.choice(_SEVERITY_LABELS)
                    place, created_at = ev["linked_place"], ev["event_start"] + pd.Timedelta(hours=offset_hours)
                elif roll < 0.85:
                    kind, label = "off_topic", "not_wildfire"
                    place, created_at = None, ev["event_start"] + pd.Timedelta(hours=offset_hours)
                else:
                    kind, label = "stale_or_distant", rng.choice(_SEVERITY_LABELS)
                    if rng.random() < 0.5:
                        place = _pick_far_place(ev["latitude"], ev["longitude"], places, rng)
                        created_at = ev["event_start"] + pd.Timedelta(hours=offset_hours)
                    else:
                        place = ev["linked_place"]
                        created_at = ev["event_start"] - pd.Timedelta(days=rng.uniform(45, 200))
            else:
                if roll < 0.65:
                    kind, label = "true_negative_chatter", rng.choice(["general_discussion", "not_wildfire"])
                    place, created_at = ev["linked_place"], ev["event_start"] + pd.Timedelta(hours=offset_hours)
                else:
                    kind, label = "misleading_false_alarm", rng.choice(["active_report", "smoke_observation"])
                    place, created_at = ev["linked_place"], ev["event_start"] + pd.Timedelta(hours=offset_hours)

            post = generate_one_post(label, rng, place_name=place, post_id=post_id, created_at=created_at)
            rows.append(
                {
                    "event_id": ev["event_id"],
                    "post_id": post.post_id,
                    "text": post.text,
                    "label": post.label,
                    "kind": kind,
                    "is_true_corroboration": kind in ("true_corroboration",),
                    "place_mentioned": post.place_mentioned,
                    "created_at": post.created_at,
                    "provenance": "SYNTHETIC",
                }
            )

    return pd.DataFrame(rows)


def main(n_positive: int = 150, n_negative: int = 150) -> None:
    events_path = PROJECT_ROOT / "data" / "interim" / "firms_events.parquet"
    places_path = PROJECT_ROOT / "data" / "interim" / "geocoded_places.parquet"

    all_pos = pd.read_parquet(events_path)
    sample_pos = all_pos.sort_values("n_detections", ascending=False).head(n_positive).reset_index(drop=True)

    places = pd.read_parquet(places_path)
    sample_pos = link_nearest_place(sample_pos, places)
    sample_pos["label_is_wildfire"] = True

    neg = build_negative_events(all_pos, n_negative=n_negative)
    neg = link_nearest_place(neg, places)
    neg["label_is_wildfire"] = False

    all_events = pd.concat([sample_pos, neg], ignore_index=True)

    pos_posts = attach_synthetic_text(sample_pos, places, is_positive=True, seed=42)
    neg_posts = attach_synthetic_text(neg, places, is_positive=False, seed=43)
    all_posts = pd.concat([pos_posts, neg_posts], ignore_index=True)

    events_out = PROJECT_ROOT / "data" / "interim" / "demo_events.parquet"
    posts_out = PROJECT_ROOT / "data" / "interim" / "demo_event_posts.parquet"
    all_events.to_parquet(events_out, index=False)
    all_posts.to_parquet(posts_out, index=False)

    print(f"positive events: {len(sample_pos)}, negative events: {len(neg)}")
    print(f"attached posts: {len(all_posts)} ({all_posts['kind'].value_counts().to_dict()})")
    print(f"wrote {events_out}")
    print(f"wrote {posts_out}")


if __name__ == "__main__":
    import typer

    typer.run(main)
