import pandas as pd

from src.etl.build_demo_events import (
    NEG_MIN_DISTANCE_KM,
    attach_synthetic_text,
    build_negative_events,
    link_nearest_place,
)
from src.geospatial.distance import haversine_km


def _places_df():
    return pd.DataFrame(
        [
            {"name": "Flagstaff", "place_type": "city", "latitude": 35.1987, "longitude": -111.6513},
            {"name": "Boise", "place_type": "city", "latitude": 43.6150, "longitude": -116.2023},
            {"name": "Reno", "place_type": "city", "latitude": 39.5296, "longitude": -119.8138},
        ]
    )


def test_link_nearest_place_picks_closest():
    events = pd.DataFrame([{"latitude": 35.2, "longitude": -111.65}])  # right next to Flagstaff
    linked = link_nearest_place(events, _places_df())
    assert linked.iloc[0]["linked_place"] == "Flagstaff"


def test_build_negative_events_respects_min_distance_and_time():
    positives = pd.DataFrame(
        [
            {
                "latitude": 37.0, "longitude": -120.0,
                "event_start": pd.Timestamp("2026-07-01"), "event_end": pd.Timestamp("2026-07-03"),
                "region": "California",
            }
        ]
    )
    neg = build_negative_events(positives, n_negative=5, seed=1)
    assert len(neg) <= 5
    for _, row in neg.iterrows():
        if row["region"] == "California":
            dist = haversine_km(row["latitude"], row["longitude"], 37.0, -120.0)
            hours = abs((row["event_start"] - pd.Timestamp("2026-07-01")).total_seconds() / 3600)
            assert dist >= NEG_MIN_DISTANCE_KM or hours >= 72.0


def test_build_negative_events_label_and_id():
    positives = pd.DataFrame(
        [{"latitude": 37.0, "longitude": -120.0, "event_start": pd.Timestamp("2026-07-01"),
          "event_end": pd.Timestamp("2026-07-01"), "region": "California"}]
    )
    neg = build_negative_events(positives, n_negative=3, seed=2)
    assert all(neg["event_id"].str.startswith("neg_evt_"))
    assert (neg["n_detections"] == 0).all()


def test_attach_synthetic_text_positive_produces_nonempty_text_and_kinds():
    events = pd.DataFrame(
        [
            {
                "event_id": "evt_1", "latitude": 35.2, "longitude": -111.65,
                "event_start": pd.Timestamp("2026-07-01"), "linked_place": "Flagstaff",
            }
        ]
    )
    posts = attach_synthetic_text(events, _places_df(), is_positive=True, posts_per_event=20, seed=5)
    assert len(posts) == 20
    assert posts["text"].str.len().min() > 0
    assert set(posts["kind"].unique()) <= {"true_corroboration", "off_topic", "stale_or_distant"}
    # with 20 draws at 70% probability, true_corroboration should be the plurality
    assert posts["kind"].value_counts().idxmax() == "true_corroboration"


def test_attach_synthetic_text_negative_has_misleading_false_alarms():
    events = pd.DataFrame(
        [
            {
                "event_id": "neg_1", "latitude": 37.0, "longitude": -120.0,
                "event_start": pd.Timestamp("2026-07-01"), "linked_place": "Reno",
            }
        ]
    )
    posts = attach_synthetic_text(events, _places_df(), is_positive=False, posts_per_event=20, seed=6)
    assert "misleading_false_alarm" in posts["kind"].unique()
    misleading = posts[posts["kind"] == "misleading_false_alarm"]
    assert (misleading["is_true_corroboration"] == False).all()  # noqa: E712
    assert misleading["label"].isin(["active_report", "smoke_observation"]).all()
