"""Geographic distance and spatial-compatibility scoring.

Spatial compatibility is NOT string matching ("Flagstaff" == "Flagstaff"). It is a continuous
score derived from great-circle distance between a satellite/event coordinate and a geocoded
mention, discounted by how precise the mention's place-type is. A post that says "California"
should not get the same spatial credit as one that says "Flagstaff", even at the same raw
distance, because the implied search radius is completely different -- see docs/methodology.md
for the derivation of the per-place-type decay scale.
"""

from __future__ import annotations

import math

from src.config import load_config

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points in kilometers."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def spatial_compatibility(
    distance_km: float | None,
    place_type: str = "unknown",
    geocode_confidence: float = 1.0,
) -> float:
    """Convert a distance + place-type into a [0, 1] compatibility score.

    score = exp(-distance_km / scale_km[place_type]) * geocode_confidence

    Missing distance (no coordinates could be resolved) returns 0.0 rather than raising --
    a corroborating post with no resolvable location contributes nothing to spatial evidence,
    which is a deliberate, documented modeling choice (see docs/limitations.md).
    """
    if distance_km is None or geocode_confidence <= 0.0:
        return 0.0

    cfg = load_config("geospatial")["spatial_compatibility"]
    scale = cfg["scale_km"].get(place_type, cfg["scale_km"]["unknown"])
    max_dist = cfg["max_considered_distance_km"]

    if distance_km > max_dist:
        return 0.0

    raw = math.exp(-distance_km / scale)
    return max(0.0, min(1.0, raw * geocode_confidence))
