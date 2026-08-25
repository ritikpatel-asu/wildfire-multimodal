"""Shared wildfire event schema.

This is the canonical data model that every subsystem (vision, NLP, geospatial, fusion, API,
frontend) reads and writes. Rather than joining a satellite-image table to a Reddit-post table
by convenience, every piece of evidence is normalized into an Event with explicit provenance,
so it is always possible to answer "is this real data, synthetic data, or a simulated replay?"
for any field downstream. See docs/data.md for the full data-quality and provenance policy.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Provenance(str, Enum):
    """Where a piece of data actually came from. Never silently mix these when reporting results."""

    REAL = "REAL"
    SYNTHETIC = "SYNTHETIC"
    SIMULATED_STREAM = "SIMULATED_STREAM"


class AlertLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ImageEvidence(BaseModel):
    image_id: str
    source_path: str
    provenance: Provenance
    vision_probability: float = Field(ge=0.0, le=1.0)
    patch_probabilities: list[float] | None = None
    num_patches: int | None = None
    model_version: str | None = None


class TextEvidence(BaseModel):
    post_id: str
    text: str
    provenance: Provenance
    created_at: datetime | None = None
    text_probability: float = Field(ge=0.0, le=1.0)
    predicted_label: str | None = None
    extracted_locations: list[str] = Field(default_factory=list)
    model_version: str | None = None

    @field_validator("text")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if len(v.strip()) < 3:
            raise ValueError("text must be at least 3 characters")
        return v


class ExtractedLocation(BaseModel):
    raw_text: str
    normalized_name: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    place_type: str = "unknown"  # city | county | state | park_or_forest | landmark | unknown
    geocode_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class WildfireEvent(BaseModel):
    """A single event-level record: one real (or simulated-real) wildfire episode plus whatever
    corroborating evidence has been attached to it."""

    event_id: str
    event_timestamp: datetime
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    region: str | None = None
    event_provenance: Provenance

    image_evidence: list[ImageEvidence] = Field(default_factory=list)
    image_probability: float | None = Field(default=None, ge=0.0, le=1.0)

    text_evidence: list[TextEvidence] = Field(default_factory=list)
    text_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    extracted_locations: list[ExtractedLocation] = Field(default_factory=list)

    spatial_distance_km: float | None = None
    spatial_compatibility: float | None = Field(default=None, ge=0.0, le=1.0)
    temporal_distance_hours: float | None = None
    temporal_compatibility: float | None = Field(default=None, ge=0.0, le=1.0)

    source_count: int = 0
    data_quality_score: float = Field(default=1.0, ge=0.0, le=1.0)

    fusion_score: float | None = Field(default=None, ge=0.0, le=1.0)
    alert_level: AlertLevel = AlertLevel.NONE

    # ground-truth label for evaluation, when known (only populated for labeled demo/eval events)
    label_is_wildfire: bool | None = None

    class Config:
        use_enum_values = False
