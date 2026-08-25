import pandas as pd

from src.inference.simulate_stream import build_arrival_log, replay


def _events():
    return pd.DataFrame(
        [
            {
                "event_id": "e1", "event_start": pd.Timestamp("2026-08-01T10:00:00"),
                "region": "California", "n_detections": 5, "provenance": "REAL", "linked_place": "Chico",
            },
            {
                "event_id": "e2", "event_start": pd.Timestamp("2026-08-01T08:00:00"),
                "region": "Oregon", "n_detections": 3, "provenance": "REAL", "linked_place": "Bend",
            },
        ]
    )


def _posts():
    return pd.DataFrame(
        [
            {
                "event_id": "e1", "created_at": pd.Timestamp("2026-08-01T10:30:00"),
                "text": "smoke near Chico", "provenance": "SYNTHETIC",
            },
            {
                "event_id": "e2", "created_at": pd.Timestamp("2026-08-01T07:45:00"),
                "text": "fire near Bend", "provenance": "SYNTHETIC",
            },
        ]
    )


def test_build_arrival_log_is_chronologically_sorted():
    arrivals = build_arrival_log(_events(), _posts())
    timestamps = [a.timestamp for a in arrivals]
    assert timestamps == sorted(timestamps)


def test_build_arrival_log_includes_both_kinds():
    arrivals = build_arrival_log(_events(), _posts())
    kinds = {a.kind for a in arrivals}
    assert kinds == {"satellite_detection", "text_post"}
    assert len(arrivals) == 4


def test_replay_instant_mode_yields_all_without_blocking():
    arrivals = build_arrival_log(_events(), _posts())
    replayed = list(replay(arrivals, speed_multiplier=0))
    assert len(replayed) == len(arrivals)


def test_replay_respects_max_events():
    arrivals = build_arrival_log(_events(), _posts())
    replayed = list(replay(arrivals, speed_multiplier=0, max_events=2))
    assert len(replayed) == 2
