from src.etl.build_vision_splits import (
    SPLIT_RATIOS,
    assign_split,
    cell_id,
    is_in_buffer,
    parse_coords,
)


def test_parse_coords_valid():
    assert parse_coords("-113.91777,50.901087.jpg") == (-113.91777, 50.901087)


def test_parse_coords_invalid():
    assert parse_coords("not_a_coord.jpg") is None


def test_cell_id_groups_nearby_points_together():
    a = cell_id(-113.001, 50.001, grid_deg=0.05)
    b = cell_id(-113.02, 50.02, grid_deg=0.05)
    assert a == b


def test_cell_id_separates_far_points():
    a = cell_id(-113.0, 50.0, grid_deg=0.05)
    b = cell_id(-114.0, 51.0, grid_deg=0.05)
    assert a != b


def test_is_in_buffer_near_edge():
    # grid_deg=0.05, buffer=0.01: a point at lon fraction 0.001 is within 0.01 of the lower edge
    assert is_in_buffer(-113.001, 50.03, grid_deg=0.05, buffer_deg=0.01) is True


def test_is_in_buffer_center_of_cell():
    # fraction ~0.025 is right in the middle of a 0.05 cell, far from any edge
    assert is_in_buffer(-113.025, 50.025, grid_deg=0.05, buffer_deg=0.01) is False


def test_assign_split_deterministic():
    assert assign_split("5_10", seed=42) == assign_split("5_10", seed=42)


def test_assign_split_only_valid_labels():
    for i in range(200):
        s = assign_split(f"cell_{i}", seed=1)
        assert s in SPLIT_RATIOS


def test_assign_split_roughly_matches_ratios():
    splits = [assign_split(f"cell_{i}", seed=7) for i in range(5000)]
    train_frac = splits.count("train") / len(splits)
    # hash-based assignment won't be exact, but should be within a few points of the 0.7 target
    assert 0.65 <= train_frac <= 0.75
