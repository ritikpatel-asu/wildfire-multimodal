"""API tests using FastAPI's TestClient.

Split into two tiers:
  - fast/CI-safe tests: request validation and metadata endpoints that degrade gracefully (empty
    list / None) when the offline pipeline hasn't been run, so they pass on a fresh checkout.
  - `@pytest.mark.integration` tests: exercise real trained model checkpoints (NLP, fusion) and/or
    live Nominatim geocoding network calls. These require the full local pipeline to have been run
    first (see docs/deployment.md) and are excluded from the default CI run via
    `pytest -m "not integration"` (project spec section 32: no expensive/network-dependent steps
    on every commit).
"""

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.integration
def test_list_events():
    resp = client.get("/api/events?limit=5")
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "DEMO_PRECOMPUTED"
    assert len(body["events"]) <= 5


@pytest.mark.integration
def test_list_events_filter_by_label():
    resp = client.get("/api/events?label=true&limit=10")
    assert resp.status_code == 200
    body = resp.json()
    assert all(e["label_is_wildfire"] is True for e in body["events"])


@pytest.mark.integration
def test_get_event_not_found():
    resp = client.get("/api/events/does_not_exist_12345")
    assert resp.status_code == 404


@pytest.mark.integration
def test_get_event_valid_id_returns_explanation():
    events = client.get("/api/events?limit=1").json()["events"]
    if not events:
        pytest.skip("no events available in this environment")
    event_id = events[0]["event_id"]
    resp = client.get(f"/api/events/{event_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert "explanation" in body
    assert "final_confidence" in body["explanation"]


@pytest.mark.integration
def test_predict_text_live():
    resp = client.post("/api/predict/text", json={"text": "Evacuation order issued near Flagstaff"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "LIVE_MODEL_INFERENCE"
    assert "predicted_label" in body
    assert 0 <= body["relevance_probability"] <= 1


def test_predict_text_rejects_empty():
    resp = client.post("/api/predict/text", json={"text": ""})
    assert resp.status_code == 422


def test_predict_text_rejects_missing_field():
    resp = client.post("/api/predict/text", json={})
    assert resp.status_code == 422


@pytest.mark.integration
def test_predict_event_corroboration_live():
    resp = client.post(
        "/api/predict/event-corroboration",
        json={
            "text": "Fire crews on scene near Flagstaff, flames visible",
            "event_latitude": 35.1987,
            "event_longitude": -111.6513,
            "event_time": "2026-08-01T12:00:00",
            "post_time": "2026-08-01T13:00:00",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["spatial_compatibility"] <= 1
    assert 0 <= body["temporal_compatibility"] <= 1


def test_predict_event_corroboration_invalid_coordinates():
    resp = client.post(
        "/api/predict/event-corroboration",
        json={
            "text": "test",
            "event_latitude": 999,
            "event_longitude": -111.6513,
            "event_time": "2026-08-01T12:00:00",
            "post_time": "2026-08-01T13:00:00",
        },
    )
    assert resp.status_code == 422


def test_model_performance():
    resp = client.get("/api/model-performance")
    assert resp.status_code == 200
    assert resp.json()["mode"] == "DEMO_PRECOMPUTED"


def test_ablation_results():
    resp = client.get("/api/ablation")
    assert resp.status_code in (200, 503)


def test_data_quality():
    resp = client.get("/api/data-quality")
    assert resp.status_code == 200


def test_mlflow_runs():
    resp = client.get("/api/mlflow/runs?limit=5")
    assert resp.status_code == 200
    assert len(resp.json()["runs"]) <= 5
