"""FastAPI application: the wildfire multimodal intelligence API.

Serves precomputed demo/event data (fast, no model loading needed for browsing) alongside live
model inference routes (/predict/text) that actually run the trained DistilBERT + NER/geocoding
pipeline. The distinction between DEMO/PRECOMPUTED and LIVE INFERENCE is always explicit in each
response (see the `mode` field), per project spec section 40.
"""

from __future__ import annotations

import logging
import math
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api import data_access
from src.config import load_config
from src.inference.pipeline import explain_event, score_event_corroboration_live, score_text_live

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("wildfire_api")

api_cfg = load_config("api")

app = FastAPI(
    title="Wildfire Multimodal Intelligence API",
    description=(
        "Event-level wildfire corroboration API combining satellite-tile vision classification, "
        "social-media text relevance classification, and geospatial/temporal reasoning. Confidence "
        "scores are statistical corroboration estimates, not operational wildfire detections."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=api_cfg["cors_origins"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_start_time = time.time()


# ---------- request/response models ----------


class TextScoreRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class EventCorroborationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    event_latitude: float = Field(ge=-90, le=90)
    event_longitude: float = Field(ge=-180, le=180)
    event_time: datetime
    post_time: datetime


# ---------- health & meta ----------


@app.get("/health")
def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - _start_time, 1)}


# ---------- events ----------


def _clean_for_json(record: dict) -> dict:
    return {
        k: (None if isinstance(v, float) and math.isnan(v) else v)
        for k, v in record.items()
    }


@app.get("/api/events")
def list_events(
    label: bool | None = Query(default=None, description="Filter by label_is_wildfire"),
    alert_level_min: float | None = Query(default=None, ge=0, le=1, description="Minimum learned_score"),
    limit: int = Query(default=50, le=300),
):
    events = data_access.get_fusion_events()
    if events.empty:
        raise HTTPException(
            status_code=503, detail="Event data not yet built -- run the src/etl and src/fusion pipeline"
        )

    df = events.copy()
    if label is not None:
        df = df[df["label_is_wildfire"] == label]

    fusion_model = data_access.get_fusion_model()
    if fusion_model is not None:
        df["learned_score"] = fusion_model.predict_proba(df)
        if alert_level_min is not None:
            df = df[df["learned_score"] >= alert_level_min]

    df = df.head(limit)
    records = [_clean_for_json(r) for r in df.to_dict(orient="records")]
    return {"mode": "DEMO_PRECOMPUTED", "count": len(records), "events": records}


@app.get("/api/events/{event_id}")
def get_event(event_id: str):
    events = data_access.get_fusion_events()
    row = events[events["event_id"] == event_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"event {event_id} not found")

    event_dict = _clean_for_json(row.iloc[0].to_dict())
    fusion_model = data_access.get_fusion_model()
    explanation = explain_event(event_dict, fusion_model=fusion_model)

    posts_path_ok = True
    try:
        import pandas as pd

        from src.config import PROJECT_ROOT

        posts = pd.read_parquet(PROJECT_ROOT / "data" / "interim" / "demo_event_posts_featured.parquet")
        related_posts = posts[posts["event_id"] == event_id].to_dict(orient="records")
    except FileNotFoundError:
        posts_path_ok = False
        related_posts = []

    return {
        "mode": "DEMO_PRECOMPUTED",
        "event": event_dict,
        "explanation": explanation,
        "related_posts": related_posts if posts_path_ok else [],
    }


# ---------- live inference ----------


@app.post("/api/predict/text")
def predict_text(request: TextScoreRequest):
    result = score_text_live(request.text)
    return {"mode": "LIVE_MODEL_INFERENCE", **result}


@app.post("/api/predict/event-corroboration")
def predict_event_corroboration(request: EventCorroborationRequest):
    result = score_event_corroboration_live(
        text=request.text,
        event_latitude=request.event_latitude,
        event_longitude=request.event_longitude,
        event_time=request.event_time,
        post_time=request.post_time,
    )
    return {"mode": "LIVE_MODEL_INFERENCE", **result}


# ---------- model performance / experiment tracking ----------


@app.get("/api/model-performance")
def model_performance():
    return {"mode": "DEMO_PRECOMPUTED", **data_access.get_model_performance_summary()}


@app.get("/api/ablation")
def ablation_results():
    df = data_access.get_ablation_results()
    if df.empty:
        raise HTTPException(status_code=503, detail="Ablation results not yet built")
    return {"mode": "DEMO_PRECOMPUTED", "results": df.to_dict(orient="records")}


@app.get("/api/mlflow/runs")
def mlflow_runs(limit: int = Query(default=50, le=200)):
    return {"mode": "DEMO_PRECOMPUTED", "runs": data_access.list_mlflow_runs(limit=limit)}


# ---------- data quality ----------


@app.get("/api/data-quality")
def data_quality():
    return {
        "mode": "DEMO_PRECOMPUTED",
        "vision_quality": data_access.get_vision_quality_report(),
        "vision_leakage_audit": data_access.get_vision_leakage_report(),
    }
