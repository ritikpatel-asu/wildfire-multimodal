from datetime import datetime

import pytest

from src.geospatial.distance import haversine_km, spatial_compatibility
from src.geospatial.temporal import hours_between, temporal_compatibility


def test_haversine_zero_distance():
    assert haversine_km(34.05, -118.25, 34.05, -118.25) == pytest.approx(0.0, abs=1e-6)


def test_haversine_known_distance_la_to_sf():
    # Los Angeles to San Francisco is ~559 km great-circle
    d = haversine_km(34.0522, -118.2437, 37.7749, -122.4194)
    assert 550 <= d <= 570


def test_spatial_compatibility_decreases_with_distance():
    near = spatial_compatibility(1.0, place_type="city")
    far = spatial_compatibility(100.0, place_type="city")
    assert near > far
    assert 0.0 <= far <= near <= 1.0


def test_spatial_compatibility_none_distance_is_zero():
    assert spatial_compatibility(None) == 0.0


def test_spatial_compatibility_wider_place_type_more_forgiving():
    # the same raw distance should be scored more compatible for a coarse place type (state)
    # than a precise one (city), since "California" implies a much larger search radius
    city_score = spatial_compatibility(50.0, place_type="city")
    state_score = spatial_compatibility(50.0, place_type="state")
    assert state_score > city_score


def test_spatial_compatibility_beyond_max_distance_is_zero():
    assert spatial_compatibility(10000.0, place_type="state") == 0.0


def test_temporal_compatibility_half_life():
    cfg_half_life = 6.0  # matches configs/temporal.yaml half_life_hours
    score = temporal_compatibility(cfg_half_life)
    assert score == pytest.approx(0.5, abs=0.01)


def test_temporal_compatibility_zero_delta_is_one():
    assert temporal_compatibility(0.0) == pytest.approx(1.0, abs=1e-6)


def test_temporal_compatibility_none_is_zero():
    assert temporal_compatibility(None) == 0.0


def test_temporal_compatibility_pre_event_penalized():
    after = temporal_compatibility(5.0)
    before = temporal_compatibility(-5.0)
    assert before < after


def test_temporal_compatibility_beyond_max_is_zero():
    assert temporal_compatibility(1000.0) == 0.0


def test_hours_between():
    t1 = datetime(2024, 8, 1, 12, 0, 0)
    t2 = datetime(2024, 8, 1, 6, 0, 0)
    assert hours_between(t1, t2) == pytest.approx(6.0)
    assert hours_between(t2, t1) == pytest.approx(-6.0)
