"""High-level inference functions used by the API -- thin wrappers around the trained models and
geospatial utilities that assemble a single, API-friendly result object per call.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.fusion.models import LearnedFusionModel, baseline_weighted_fusion
from src.geospatial.distance import haversine_km, spatial_compatibility
from src.geospatial.geocode import geocode_location
from src.geospatial.ner import extract_locations
from src.geospatial.temporal import hours_between, temporal_compatibility
from src.nlp.inference import score_texts


def score_text_live(text: str) -> dict:
    """Score a single arbitrary piece of text: NLP relevance + extracted, geocoded locations.
    This is genuine LIVE MODEL INFERENCE (not precomputed), used by the API's /predict/text route.
    """
    nlp_result = score_texts([text])[0]
    locations = extract_locations(text)

    resolved_locations = []
    for loc in locations:
        geo = geocode_location(loc["raw_text"], place_type=loc["place_type"])
        resolved_locations.append(
            {
                "raw_text": loc["raw_text"],
                "place_type": loc["place_type"],
                "latitude": geo["latitude"] if geo else None,
                "longitude": geo["longitude"] if geo else None,
                "geocode_confidence": geo["confidence"] if geo else 0.0,
            }
        )

    return {
        "text": text,
        "predicted_label": nlp_result["predicted_label"],
        "label_probabilities": nlp_result["label_probabilities"],
        "relevance_probability": nlp_result["relevance_probability"],
        "extracted_locations": resolved_locations,
    }


def score_event_corroboration_live(
    text: str, event_latitude: float, event_longitude: float, event_time: datetime, post_time: datetime
) -> dict:
    """Given a piece of text and a candidate event's coordinates/time, compute the full
    live corroboration breakdown (NLP relevance + spatial + temporal compatibility)."""
    text_result = score_text_live(text)

    best_spatial = 0.0
    best_location = None
    for loc in text_result["extracted_locations"]:
        if loc["latitude"] is None:
            continue
        dist_km = haversine_km(event_latitude, event_longitude, loc["latitude"], loc["longitude"])
        score = spatial_compatibility(
            dist_km, place_type=loc["place_type"], geocode_confidence=loc["geocode_confidence"]
        )
        if score > best_spatial:
            best_spatial = score
            best_location = {**loc, "distance_km": dist_km}

    delta_hours = hours_between(post_time, event_time)
    temporal_score = temporal_compatibility(delta_hours)

    return {
        **text_result,
        "spatial_compatibility": best_spatial,
        "best_matching_location": best_location,
        "temporal_compatibility": temporal_score,
        "temporal_delta_hours": delta_hours,
    }


def explain_event(event: dict, fusion_model: LearnedFusionModel | None = None) -> dict:
    """Format the "why was this event flagged" evidence breakdown (project spec section 17)."""
    features = {
        "vision_probability": event.get("vision_probability"),
        "text_probability": event.get("text_probability"),
        "spatial_compatibility": event.get("spatial_compatibility"),
        "temporal_compatibility": event.get("temporal_compatibility"),
        "data_quality": event.get("data_quality_score"),
    }
    df_row = pd.DataFrame([event])
    baseline_score = float(baseline_weighted_fusion(df_row)[0])
    learned_score = float(fusion_model.predict_proba(df_row)[0]) if fusion_model is not None else None

    return {
        "event_id": event.get("event_id"),
        "evidence": features,
        "baseline_confidence": baseline_score,
        "learned_confidence": learned_score,
        "final_confidence": learned_score if learned_score is not None else baseline_score,
        "note": (
            "Confidence values are statistical corroboration estimates from independently "
            "trained models, not a causal or certain determination that a wildfire is occurring."
        ),
    }
