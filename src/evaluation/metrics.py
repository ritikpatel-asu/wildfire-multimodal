"""Shared binary-classification metric computation, used identically by the vision track
(src/vision/train.py) and the fusion track (src/fusion/train.py) so "ROC-AUC" means the same
computation everywhere in this project rather than two hand-copied, potentially-drifting versions.

Project spec section 15: "Do not rely on accuracy when the dataset is imbalanced" -- every caller
gets ROC-AUC and PR-AUC alongside accuracy for exactly that reason.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """ROC-AUC, PR-AUC, precision, recall, F1, accuracy for a binary classifier's probability
    output. ROC-AUC/PR-AUC are undefined with only one class present in `y_true` -- reported as
    NaN in that case rather than raising, so a caller evaluating a small/skewed subset (e.g. the
    ablation study's vision-uncertain slice) doesn't crash, just gets an honestly-undefined value.
    """
    y_pred = (y_prob >= threshold).astype(int)
    has_both_classes = len(set(y_true.tolist())) > 1
    return {
        "roc_auc": roc_auc_score(y_true, y_prob) if has_both_classes else float("nan"),
        "pr_auc": average_precision_score(y_true, y_prob) if has_both_classes else float("nan"),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": float((y_pred == y_true).mean()),
    }
