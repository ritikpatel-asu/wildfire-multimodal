"""Overlapping-patch extraction and aggregation for larger satellite scenes.

Dataset-agnostic and unit-tested against synthetic arrays (see tests/test_patching.py). The
project's native vision dataset ships as pre-tiled 350x350 chips (see docs/data.md for why), so
this module is exercised directly in the vision inference pipeline (src/inference/pipeline.py)
against larger composite/mosaic scenes rather than the native training tiles -- documented
honestly in docs/methodology.md rather than silently applied to already-tile-sized images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Patch:
    array: np.ndarray
    row: int  # top-left row offset in the source image
    col: int  # top-left col offset in the source image
    is_valid: bool


def extract_patches(
    image: np.ndarray,
    patch_size: int = 128,
    overlap: float = 0.25,
    min_valid_std: float = 2.0,
) -> list[Patch]:
    """Slide a (patch_size x patch_size) window across `image` (H, W, C) with the given overlap
    fraction. Patches whose pixel standard deviation falls below `min_valid_std` are flagged
    invalid (near-uniform regions -- typically padding, cloud-out, or sensor no-data fill) but
    still returned so callers can inspect/report how many were discarded, per project spec
    section 7 ("remove invalid/empty patches").
    """
    if image.ndim != 3:
        raise ValueError(f"expected image shape (H, W, C), got {image.shape}")
    h, w = image.shape[:2]
    if patch_size > h or patch_size > w:
        raise ValueError(f"patch_size {patch_size} exceeds image dimensions {(h, w)}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap must be in [0, 1)")

    stride = max(1, int(patch_size * (1 - overlap)))

    patches: list[Patch] = []
    rows = list(range(0, h - patch_size + 1, stride))
    cols = list(range(0, w - patch_size + 1, stride))
    if rows[-1] != h - patch_size:
        rows.append(h - patch_size)
    if cols[-1] != w - patch_size:
        cols.append(w - patch_size)

    for r in rows:
        for c in cols:
            crop = image[r : r + patch_size, c : c + patch_size]
            is_valid = float(crop.std()) >= min_valid_std
            patches.append(Patch(array=crop, row=r, col=c, is_valid=is_valid))

    return patches


def aggregate_patch_predictions(
    patch_probs: list[float],
    method: str = "max_topk_mean",
    topk: int = 3,
) -> float:
    """Combine per-patch fire probabilities into a single image/event-level probability.

    Three strategies are implemented so the choice can be justified empirically rather than
    assumed (project spec section 7: "do not arbitrarily average... compare alternatives"):

    - "mean": average of all patch probabilities. Simple, but a small hot patch in an otherwise
      cold scene gets diluted to a low score -- undercounts small/localized fires.
    - "max": the single highest patch probability. Sensitive to small fires, but a single noisy
      false-positive patch (glare, bright rooftop) drives the whole image to a false alarm.
    - "max_topk_mean" (default): mean of the top-k highest patch probabilities. A compromise --
      requires several patches to agree the region looks like fire (robust to one noisy patch)
      while still being sensitive to fires that only cover a fraction of the scene (unlike a
      full mean). See docs/methodology.md for the empirical comparison on validation data.
    """
    if not patch_probs:
        return 0.0
    probs = np.asarray(patch_probs, dtype=np.float64)

    if method == "mean":
        return float(probs.mean())
    if method == "max":
        return float(probs.max())
    if method == "max_topk_mean":
        k = min(topk, len(probs))
        top_indices = np.argpartition(probs, -k)[-k:]
        return float(probs[top_indices].mean())

    raise ValueError(f"unknown aggregation method: {method}")
