import numpy as np
import pandas as pd

from src.fusion.models import LearnedFusionModel, baseline_weighted_fusion


def _make_df(n=40, seed=0):
    rng = np.random.default_rng(seed)
    vision = rng.uniform(0, 1, n)
    text = rng.uniform(0, 1, n)
    spatial = rng.uniform(0, 1, n)
    temporal = rng.uniform(0, 1, n)
    y = ((vision + text + spatial) / 3 > 0.5).astype(int)
    df = pd.DataFrame(
        {
            "vision_probability": vision,
            "text_probability": text,
            "spatial_compatibility": spatial,
            "temporal_compatibility": temporal,
            "source_count": rng.integers(1, 5, n),
            "data_quality_score": rng.uniform(0.5, 1, n),
        }
    )
    return df, pd.Series(y)


def test_baseline_weighted_fusion_range():
    df, _ = _make_df()
    scores = baseline_weighted_fusion(df)
    assert scores.min() >= 0 and scores.max() <= 1
    assert len(scores) == len(df)


def test_baseline_weighted_fusion_monotonic_in_vision():
    df = pd.DataFrame(
        {
            "vision_probability": [0.0, 1.0],
            "text_probability": [0.5, 0.5],
            "spatial_compatibility": [0.5, 0.5],
            "temporal_compatibility": [0.5, 0.5],
            "data_quality_score": [0.5, 0.5],
        }
    )
    scores = baseline_weighted_fusion(df)
    assert scores[1] > scores[0]


def test_baseline_handles_missing_columns_gracefully():
    df = pd.DataFrame({"vision_probability": [0.9], "text_probability": [0.1]})
    scores = baseline_weighted_fusion(df)
    assert 0 <= scores[0] <= 1


def test_learned_fusion_fits_and_predicts_in_range():
    df, y = _make_df(n=60)
    model = LearnedFusionModel()
    model.fit(df, y)
    preds = model.predict_proba(df)
    assert preds.min() >= 0 and preds.max() <= 1
    assert len(preds) == len(df)


def test_learned_fusion_handles_nan_features():
    df, y = _make_df(n=30)
    df.loc[0, "spatial_compatibility"] = np.nan
    model = LearnedFusionModel()
    model.fit(df, y)
    preds = model.predict_proba(df)
    assert not np.isnan(preds).any()


def test_learned_fusion_feature_importances_sum_positive():
    df, y = _make_df(n=60)
    model = LearnedFusionModel()
    model.fit(df, y)
    importances = model.feature_importances()
    assert set(importances.keys()) == set(model.features)
    assert sum(importances.values()) > 0


def test_learned_fusion_save_load_roundtrip(tmp_path):
    df, y = _make_df(n=40)
    model = LearnedFusionModel()
    model.fit(df, y)
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = LearnedFusionModel.load(path)
    np.testing.assert_allclose(model.predict_proba(df), loaded.predict_proba(df))
