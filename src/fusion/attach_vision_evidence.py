"""Attach vision-model evidence to demo events using REAL trained-model predictions.

No public dataset pairs real satellite imagery with real geolocated Reddit posts for the same
wildfire event, so a literal "the photo of this exact event" doesn't exist to attach. Instead,
each event draws a real vision_probability from the trained ResNet's actual held-out TEST-set
predictions (models/vision/{arch}_test_predictions.npz), stratified by the event's true label:
positive (real fire) events sample from real "wildfire"-labeled test tiles' predicted
probabilities, negative events sample from real "nowildfire"-labeled tiles'. Because these are
genuine model outputs (including the model's own real errors -- it doesn't get every tile right),
this naturally produces some "vision uncertain" events without needing to hand-inject noise,
which is exactly the scenario the project's research question is about (docs/methodology.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, load_config


def load_test_predictions(architecture: str = "resnet18") -> tuple[np.ndarray, np.ndarray]:
    cfg = load_config("vision")
    path = PROJECT_ROOT / cfg["checkpoint_dir"] / f"{architecture}_test_predictions.npz"
    data = np.load(path, allow_pickle=True)
    return data["probs"], data["labels"]


def sample_vision_probability(
    probs: np.ndarray, labels: np.ndarray, target_label: int, n: int, rng: np.random.Generator
) -> np.ndarray:
    pool = probs[labels == target_label]
    if len(pool) == 0:
        raise ValueError(f"no test predictions available for label={target_label}")
    return rng.choice(pool, size=n, replace=True)


DEGRADED_FRACTION = 0.35
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.3, 0.7
# Sampling vision_probability i.i.d. from a ~99.5%-ROC-AUC model's real predictions gives vision
# near-perfect information across the whole demo set -- but the project's actual research
# question is whether text/spatial/temporal corroboration adds value WHEN vision is uncertain
# (cloud cover, no camera coverage, night-time). To make that regime testable rather than
# assumed, a documented ~35% of events get `vision_uncertain=True`.
#
# IMPORTANT: an earlier version of this function degraded by SHRINKING the real score toward 0.5
# (0.5 + (p-0.5)*k). That's a monotonic transform of p, and ROC-AUC depends only on score
# RANKING, not scale -- so it provably could never change ROC-AUC (a model can just learn a
# larger weight to undo the shrink), which is exactly the do-nothing result that first run
# produced. Genuine "vision is uncertain" has to mean the score carries no rank information at
# all, not just a compressed version of the same ranking -- so degraded events instead get an
# independent random draw near the decision boundary, uncorrelated with the true label, modeling
# "no usable visual signal" (e.g. cloud-obscured or no imagery available) rather than "correct but
# lower-confidence" vision.


def apply_vision_uncertainty(
    vision_probability: np.ndarray, seed: int = 7, degraded_fraction: float = DEGRADED_FRACTION
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(vision_probability)
    is_degraded = rng.random(n) < degraded_fraction
    noise = rng.uniform(UNCERTAIN_LOW, UNCERTAIN_HIGH, size=n)
    output = np.where(is_degraded, noise, vision_probability)
    return output, is_degraded


def main(architecture: str = "resnet18") -> None:
    events_path = PROJECT_ROOT / "data" / "interim" / "demo_events_featured.parquet"
    events = pd.read_parquet(events_path)

    probs, labels = load_test_predictions(architecture)
    rng = np.random.default_rng(123)

    vision_probability = np.empty(len(events))
    is_pos = events["label_is_wildfire"].to_numpy()
    n_pos, n_neg = int(is_pos.sum()), int((~is_pos).sum())
    vision_probability[is_pos] = sample_vision_probability(probs, labels, target_label=1, n=n_pos, rng=rng)
    vision_probability[~is_pos] = sample_vision_probability(probs, labels, target_label=0, n=n_neg, rng=rng)

    events["vision_probability_clear"] = vision_probability
    degraded_probability, is_uncertain = apply_vision_uncertainty(vision_probability)
    events["vision_probability"] = degraded_probability
    events["vision_uncertain"] = is_uncertain
    events["vision_model_architecture"] = architecture

    out_path = PROJECT_ROOT / "data" / "processed" / "fusion_events.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out_path, index=False)

    print(events.groupby("label_is_wildfire")["vision_probability"].describe())
    print(f"vision_uncertain: {int(is_uncertain.sum())}/{len(events)} events")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    import typer

    typer.run(main)
