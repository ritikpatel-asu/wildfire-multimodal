"""Geocoding with a persistent local cache, backed by OpenStreetMap Nominatim (free, no API key).

Not every named entity from NER should be geocoded blindly -- ambiguous or overly generic names
("Main Street", a person's name misclassified as GPE) waste rate-limited requests and produce
low-confidence noise. `geocode_location` applies basic validation, rate-limits itself per
Nominatim's usage policy, and caches every lookup (hit or miss) to disk as JSONL so repeated runs
and the test suite never re-hit the network.
"""

from __future__ import annotations

import json
import time
from threading import Lock

from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim

from src.config import load_config, resolve_path

_last_request_time = 0.0
_rate_lock = Lock()
_cache: dict[str, dict] | None = None
_geolocator: Nominatim | None = None


def _load_cache() -> dict[str, dict]:
    global _cache
    if _cache is not None:
        return _cache
    cfg = load_config("geospatial")["geocoding"]
    cache_path = resolve_path(cfg["cache_path"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _cache = {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                _cache[rec["query"]] = rec["result"]
    return _cache


def _append_cache(query: str, result: dict | None) -> None:
    cfg = load_config("geospatial")["geocoding"]
    cache_path = resolve_path(cfg["cache_path"])
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"query": query, "result": result}) + "\n")
    _load_cache()[query] = result


def _get_geolocator() -> Nominatim:
    global _geolocator
    if _geolocator is None:
        cfg = load_config("geospatial")["geocoding"]
        _geolocator = Nominatim(user_agent=cfg["user_agent"], timeout=10)
    return _geolocator


def _rate_limit() -> None:
    global _last_request_time
    cfg = load_config("geospatial")["geocoding"]
    min_interval = cfg["rate_limit_seconds"]
    with _rate_lock:
        elapsed = time.time() - _last_request_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        _last_request_time = time.time()


# OSM's `place_rank` roughly indicates specificity; we derive a coarse confidence from `type`/`class`
# rather than a raw numeric score, since Nominatim doesn't return a calibrated probability.
_TYPE_CONFIDENCE = {
    "city": 0.9,
    "town": 0.85,
    "village": 0.8,
    "administrative": 0.7,
    "county": 0.75,
    "state": 0.6,
    "national_park": 0.85,
    "forest": 0.8,
    "peak": 0.75,
}


def geocode_location(raw_text: str, place_type: str = "unknown") -> dict | None:
    """Return {latitude, longitude, normalized_name, confidence} or None if unresolvable.

    Results (including misses) are cached by the raw query string so repeated calls and tests
    never hit the network twice for the same input.
    """
    query = raw_text.strip()
    if len(query) < 3:
        return None

    cache = _load_cache()
    if query in cache:
        return cache[query]

    result = None
    try:
        _rate_limit()
        location = _get_geolocator().geocode(query, exactly_one=True, addressdetails=False)
        if location is not None:
            osm_type = location.raw.get("type") if isinstance(location.raw, dict) else None
            confidence = _TYPE_CONFIDENCE.get(osm_type, 0.5)
            cfg = load_config("geospatial")["geocoding"]
            if confidence >= cfg["min_confidence"]:
                result = {
                    "latitude": location.latitude,
                    "longitude": location.longitude,
                    "normalized_name": location.address,
                    "confidence": confidence,
                }
    except (GeocoderTimedOut, GeocoderServiceError):
        result = None

    _append_cache(query, result)
    return result
