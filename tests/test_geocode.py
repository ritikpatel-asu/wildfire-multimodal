"""Geocoding cache tests. Uses a temp cache file and a stubbed geolocator so no network call is
made -- this keeps CI fast and deterministic without depending on Nominatim availability."""

from __future__ import annotations

import src.geospatial.geocode as geocode_mod
from src.config import PROJECT_ROOT


class _FakeLocation:
    def __init__(self, lat, lon, address, osm_type):
        self.latitude = lat
        self.longitude = lon
        self.address = address
        self.raw = {"type": osm_type}


class _FakeGeolocator:
    def __init__(self, response):
        self._response = response
        self.calls = 0

    def geocode(self, query, exactly_one=True, addressdetails=False):
        self.calls += 1
        return self._response


def _reset_module_state(tmp_path, monkeypatch, min_confidence=0.4):
    cache_file = tmp_path / "geocode_cache.jsonl"
    monkeypatch.setattr(
        geocode_mod,
        "load_config",
        lambda name: {
            "geocoding": {
                "cache_path": str(cache_file.relative_to(PROJECT_ROOT))
                if cache_file.is_relative_to(PROJECT_ROOT)
                else str(cache_file),
                "user_agent": "test-agent",
                "rate_limit_seconds": 0.0,
                "min_confidence": min_confidence,
            }
        },
    )
    monkeypatch.setattr(
        geocode_mod,
        "resolve_path",
        lambda p: tmp_path / "geocode_cache.jsonl" if "geocode_cache" in p else geocode_mod.resolve_path(p),
    )
    geocode_mod._cache = None
    geocode_mod._last_request_time = 0.0
    return cache_file


def test_geocode_hits_network_once_then_caches(tmp_path, monkeypatch):
    _reset_module_state(tmp_path, monkeypatch)
    fake = _FakeGeolocator(_FakeLocation(35.19, -111.65, "Flagstaff, AZ", "city"))
    monkeypatch.setattr(geocode_mod, "_get_geolocator", lambda: fake)

    r1 = geocode_mod.geocode_location("Flagstaff")
    r2 = geocode_mod.geocode_location("Flagstaff")

    assert r1 is not None
    assert r1["latitude"] == 35.19
    assert r2 == r1
    assert fake.calls == 1  # second call must be served from cache, not the network


def test_geocode_low_confidence_type_rejected(tmp_path, monkeypatch):
    # unknown OSM types fall back to a default confidence of 0.5; raising min_confidence above
    # that should cause the result to be rejected (returns None) even though Nominatim found it.
    _reset_module_state(tmp_path, monkeypatch, min_confidence=0.55)
    fake = _FakeGeolocator(_FakeLocation(0.0, 0.0, "Somewhere", "unknown_low_conf_type"))
    monkeypatch.setattr(geocode_mod, "_get_geolocator", lambda: fake)

    result = geocode_mod.geocode_location("Ambiguous Place")
    assert result is None


def test_geocode_none_result_is_cached(tmp_path, monkeypatch):
    _reset_module_state(tmp_path, monkeypatch)
    fake = _FakeGeolocator(None)
    monkeypatch.setattr(geocode_mod, "_get_geolocator", lambda: fake)

    r1 = geocode_mod.geocode_location("Nonexistent Place Name")
    r2 = geocode_mod.geocode_location("Nonexistent Place Name")

    assert r1 is None
    assert r2 is None
    assert fake.calls == 1


def test_geocode_short_query_returns_none_without_network(tmp_path, monkeypatch):
    _reset_module_state(tmp_path, monkeypatch)
    fake = _FakeGeolocator(_FakeLocation(1.0, 1.0, "X", "city"))
    monkeypatch.setattr(geocode_mod, "_get_geolocator", lambda: fake)

    result = geocode_mod.geocode_location("NY")
    assert result is None
    assert fake.calls == 0
