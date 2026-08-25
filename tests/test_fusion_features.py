import pandas as pd

from src.fusion.features import aggregate_event_features


def test_aggregate_event_features_max_and_count():
    events = pd.DataFrame([{"event_id": "e1", "label_is_wildfire": True}])
    posts = pd.DataFrame(
        [
            {"event_id": "e1", "post_id": "p1", "text_relevance_probability": 0.1,
             "spatial_compatibility": 0.2, "temporal_compatibility": 0.9, "text_quality_valid": True,
             "n_extracted_locations": 1},
            {"event_id": "e1", "post_id": "p2", "text_relevance_probability": 0.8,
             "spatial_compatibility": 0.6, "temporal_compatibility": 0.1, "text_quality_valid": True,
             "n_extracted_locations": 0},
            {"event_id": "e1", "post_id": "p3", "text_relevance_probability": 0.3,
             "spatial_compatibility": 0.1, "temporal_compatibility": 0.4, "text_quality_valid": False,
             "n_extracted_locations": 2},
        ]
    )
    result = aggregate_event_features(posts, events)
    row = result.iloc[0]
    assert row["text_probability"] == 0.8  # max
    assert row["spatial_compatibility"] == 0.6  # max
    assert row["temporal_compatibility"] == 0.9  # max
    assert row["source_count"] == 3
    assert row["data_quality_score"] == pytest_approx(2 / 3)


def pytest_approx(x):
    import pytest

    return pytest.approx(x)


def test_aggregate_event_features_handles_event_with_no_posts():
    events = pd.DataFrame([{"event_id": "e1"}, {"event_id": "e2"}])
    posts = pd.DataFrame(
        [{"event_id": "e1", "post_id": "p1", "text_relevance_probability": 0.5,
          "spatial_compatibility": 0.5, "temporal_compatibility": 0.5, "text_quality_valid": True,
          "n_extracted_locations": 1}]
    )
    result = aggregate_event_features(posts, events)
    e2_row = result[result["event_id"] == "e2"].iloc[0]
    assert pd.isna(e2_row["source_count"])
