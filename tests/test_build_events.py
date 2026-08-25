import pandas as pd

from src.etl.build_events import build_events


def _row(lat, lon, date, time_str, region="TestRegion", frp=5.0, confidence="n"):
    return {
        "latitude": lat,
        "longitude": lon,
        "acq_date": date,
        "acq_time": time_str,
        "confidence": confidence,
        "frp": frp,
        "region": region,
    }


def test_dense_cluster_becomes_one_event():
    rows = [
        _row(35.0 + i * 0.001, -111.0 + i * 0.001, "2026-08-01", "1300")
        for i in range(6)
    ]
    df = pd.DataFrame(rows)
    events = build_events(df)
    assert len(events) == 1
    assert events.iloc[0]["n_detections"] == 6


def test_isolated_points_are_dropped_as_noise():
    # scattered far-apart single points shouldn't form dense clusters (min_samples=4 required)
    rows = [_row(30.0 + i * 5, -100.0 - i * 5, "2026-08-01", "1300") for i in range(5)]
    df = pd.DataFrame(rows)
    events = build_events(df)
    assert len(events) == 0


def test_temporal_gap_splits_into_two_events():
    early = [_row(35.0 + i * 0.001, -111.0 + i * 0.001, "2026-08-01", "1300") for i in range(5)]
    late = [_row(35.0 + i * 0.001, -111.0 + i * 0.001, "2026-08-20", "1300") for i in range(5)]
    df = pd.DataFrame(early + late)
    events = build_events(df)
    assert len(events) == 2


def test_low_confidence_detections_excluded():
    rows = [_row(35.0 + i * 0.001, -111.0 + i * 0.001, "2026-08-01", "1300", confidence="l") for i in range(6)]
    df = pd.DataFrame(rows)
    events = build_events(df)
    assert len(events) == 0


def test_event_fields_are_reasonable():
    rows = [_row(35.0 + i * 0.001, -111.0 + i * 0.001, "2026-08-01", "1300", frp=float(i)) for i in range(6)]
    df = pd.DataFrame(rows)
    events = build_events(df)
    e = events.iloc[0]
    assert 34.9 < e["latitude"] < 35.1
    assert -111.1 < e["longitude"] < -110.9
    assert e["max_frp"] == 5.0
    assert e["provenance"] == "REAL"
    assert e["event_id"].startswith("firms_evt_")
