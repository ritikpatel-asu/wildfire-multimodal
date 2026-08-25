"""Build event-level feature vectors from the demo events + their attached synthetic posts.

For each event, aggregates across its 3 attached posts:
  - text_probability: max NLP relevance probability across posts (see docs/methodology.md for why
    max rather than mean -- a single strongly on-topic report is real corroborating evidence even
    if the other two attached posts are noise; averaging would dilute it the same way a naive
    mean would dilute a small hot patch in the vision aggregation, see src/vision/patching.py).
  - spatial_compatibility / temporal_compatibility: computed PER extracted location per post
    (via real NER + geocoding + haversine distance to the event's real FIRMS coordinates, and
    real post-timestamp vs event-timestamp), then max-aggregated across posts the same way.
  - source_count: number of attached posts (a proxy for "how many independent reports").
  - data_quality_score: mean text-validity score across attached posts.

vision_probability is NOT set here -- see src/fusion/attach_vision_evidence.py, which runs after
vision model training completes and merges real trained-model predictions onto this table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT
from src.data.quality import check_text_post
from src.geospatial.distance import haversine_km, spatial_compatibility
from src.geospatial.geocode import geocode_location
from src.geospatial.ner import extract_locations
from src.geospatial.temporal import hours_between, temporal_compatibility
from src.nlp.inference import score_texts
from src.nlp.synthetic_generator import PLACES

# gazetteer fallback for NER misses -- see src/geospatial/ner.py's extract_locations docstring.
# Defensible here specifically because this project's demo events are grounded in this exact
# curated place list (src/etl/build_demo_events.py), i.e. it genuinely is "the known coverage
# area's gazetteer," not an arbitrary shortcut.
_GAZETTEER = [(name, place_type) for name, place_type, _state in PLACES]


def compute_post_level_features(posts: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    events_by_id = events.set_index("event_id")
    posts = posts.copy()

    nlp_results = score_texts(posts["text"].tolist())
    posts["text_relevance_probability"] = [r["relevance_probability"] for r in nlp_results]
    posts["nlp_predicted_label"] = [r["predicted_label"] for r in nlp_results]

    best_spatial, best_temporal, n_locations = [], [], []
    for _, post in tqdm(posts.iterrows(), total=len(posts), desc="NER + geocoding + compatibility"):
        event = events_by_id.loc[post["event_id"]]
        locations = extract_locations(post["text"], gazetteer=_GAZETTEER)
        n_locations.append(len(locations))

        spatial_scores = []
        for loc in locations:
            geo = geocode_location(loc["raw_text"], place_type=loc["place_type"])
            if geo is None:
                continue
            dist_km = haversine_km(event["latitude"], event["longitude"], geo["latitude"], geo["longitude"])
            spatial_scores.append(
                spatial_compatibility(dist_km, place_type=loc["place_type"], geocode_confidence=geo["confidence"])
            )
        best_spatial.append(max(spatial_scores) if spatial_scores else 0.0)

        delta_hours = hours_between(post["created_at"], event["event_start"])
        best_temporal.append(temporal_compatibility(delta_hours))

    posts["spatial_compatibility"] = best_spatial
    posts["temporal_compatibility"] = best_temporal
    posts["n_extracted_locations"] = n_locations
    posts["text_quality_valid"] = posts["text"].apply(lambda t: check_text_post(t)["valid"])
    return posts


def aggregate_event_features(posts_with_features: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    agg = (
        posts_with_features.groupby("event_id")
        .agg(
            text_probability=("text_relevance_probability", "max"),
            spatial_compatibility=("spatial_compatibility", "max"),
            temporal_compatibility=("temporal_compatibility", "max"),
            source_count=("post_id", "count"),
            data_quality_score=("text_quality_valid", "mean"),
            n_extracted_locations=("n_extracted_locations", "sum"),
        )
        .reset_index()
    )
    return events.merge(agg, on="event_id", how="left")


def main() -> None:
    events = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "demo_events.parquet")
    posts = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "demo_event_posts.parquet")

    posts_featured = compute_post_level_features(posts, events)
    event_features = aggregate_event_features(posts_featured, events)

    posts_out = PROJECT_ROOT / "data" / "interim" / "demo_event_posts_featured.parquet"
    events_out = PROJECT_ROOT / "data" / "interim" / "demo_events_featured.parquet"
    posts_featured.to_parquet(posts_out, index=False)
    event_features.to_parquet(events_out, index=False)

    summary_cols = ["label_is_wildfire", "text_probability", "spatial_compatibility", "temporal_compatibility"]
    print(event_features[summary_cols].groupby("label_is_wildfire").mean())
    print(f"wrote {posts_out}")
    print(f"wrote {events_out}")


if __name__ == "__main__":
    main()
