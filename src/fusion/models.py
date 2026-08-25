"""Two fusion strategies, compared empirically in docs/experiments.md.

1. `baseline_weighted_fusion`: a fixed, interpretable weighted sum of features (configs/fusion.yaml
   baseline_fusion.weights) -- zero training required, a transparent reference point.
2. `LearnedFusionModel`: a scikit-learn GradientBoostingClassifier trained on all event-level
   features. Chosen over a small neural fusion net because the feature vectors are low-dimensional
   (7 features) and the event set is small (hundreds, not millions of rows) -- regimes where GBMs
   reliably outperform and are far less prone to overfitting than an MLP, while still capturing
   feature interactions a linear model can't (e.g. "spatial compatibility only matters when text
   probability is already high"). See docs/methodology.md.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from src.config import load_config

ALL_FEATURES = [
    "vision_probability",
    "text_probability",
    "spatial_compatibility",
    "temporal_compatibility",
    "source_count",
    "data_quality_score",
]


def baseline_weighted_fusion(df: pd.DataFrame) -> np.ndarray:
    cfg = load_config("fusion")["baseline_fusion"]["weights"]
    score = np.zeros(len(df))
    total_weight = 0.0
    for feature, weight in cfg.items():
        if feature not in df.columns:
            continue
        values = df[feature].fillna(0.0).to_numpy(dtype=float)
        if feature == "source_count":
            values = np.clip(values / 5.0, 0, 1)  # normalize source_count onto [0,1]-ish scale
        score += weight * values
        total_weight += weight
    return np.clip(score / total_weight, 0, 1)


class LearnedFusionModel:
    def __init__(self, features: list[str] | None = None):
        self.features = features or ALL_FEATURES
        cfg = load_config("fusion")["learned_fusion"]
        self.model = GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], learning_rate=cfg["learning_rate"]
        )

    def _prep(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.features].copy()
        for col in self.features:
            X[col] = X[col].fillna(0.0)
        return X.to_numpy(dtype=float)

    def fit(self, df: pd.DataFrame, y: pd.Series) -> LearnedFusionModel:
        self.model.fit(self._prep(df), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._prep(df))[:, 1]

    def feature_importances(self) -> dict[str, float]:
        return dict(zip(self.features, self.model.feature_importances_))

    def save(self, path) -> None:
        joblib.dump({"model": self.model, "features": self.features}, path)

    @classmethod
    def load(cls, path) -> LearnedFusionModel:
        data = joblib.load(path)
        obj = cls(features=data["features"])
        obj.model = data["model"]
        return obj
