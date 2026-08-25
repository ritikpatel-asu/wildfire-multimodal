import numpy as np
import pytest

from src.vision.patching import aggregate_patch_predictions, extract_patches


def test_extract_patches_covers_full_image_including_remainder():
    img = np.random.randint(0, 255, size=(300, 300, 3)).astype(np.uint8)
    patches = extract_patches(img, patch_size=128, overlap=0.25)
    max_row = max(p.row for p in patches)
    max_col = max(p.col for p in patches)
    assert max_row + 128 == 300
    assert max_col + 128 == 300


def test_extract_patches_overlap_increases_patch_count():
    img = np.random.randint(0, 255, size=(256, 256, 3)).astype(np.uint8)
    few = extract_patches(img, patch_size=128, overlap=0.0)
    many = extract_patches(img, patch_size=128, overlap=0.5)
    assert len(many) >= len(few)


def test_extract_patches_flags_empty_uniform_patch_invalid():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    # edge placed at 90, deliberately NOT aligned to the 64px patch grid, so some patches
    # straddle it (textured, valid) while others fall entirely on one side (uniform, invalid)
    img[90:, 90:] = 255
    patches = extract_patches(img, patch_size=64, overlap=0.0, min_valid_std=2.0)
    assert any(not p.is_valid for p in patches)
    assert any(p.is_valid for p in patches)


def test_extract_patches_rejects_patch_larger_than_image():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_patches(img, patch_size=64)


def test_extract_patches_rejects_bad_overlap():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        extract_patches(img, patch_size=32, overlap=1.0)


def test_aggregate_empty_list_is_zero():
    assert aggregate_patch_predictions([]) == 0.0


def test_aggregate_mean():
    assert aggregate_patch_predictions([0.2, 0.4, 0.6], method="mean") == pytest.approx(0.4)


def test_aggregate_max():
    assert aggregate_patch_predictions([0.1, 0.9, 0.3], method="max") == pytest.approx(0.9)


def test_aggregate_max_topk_mean_more_robust_to_single_outlier_than_max():
    probs = [0.05, 0.05, 0.05, 0.05, 0.95]  # one hot patch, rest cold
    topk = aggregate_patch_predictions(probs, method="max_topk_mean", topk=3)
    max_only = aggregate_patch_predictions(probs, method="max")
    mean_only = aggregate_patch_predictions(probs, method="mean")
    assert mean_only < topk < max_only


def test_aggregate_unknown_method_raises():
    with pytest.raises(ValueError):
        aggregate_patch_predictions([0.5], method="nonsense")
