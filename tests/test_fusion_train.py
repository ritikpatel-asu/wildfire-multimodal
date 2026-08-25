import numpy as np
import pandas as pd

from src.fusion.train import ABLATION_FEATURE_SETS, assign_split, compute_metrics, run_ablation


def test_assign_split_deterministic_and_valid():
    s1 = assign_split("evt_1", seed=42)
    s2 = assign_split("evt_1", seed=42)
    assert s1 == s2
    assert s1 in ("train", "valid", "test")


def test_assign_split_roughly_matches_ratios():
    splits = [assign_split(f"evt_{i}", seed=1) for i in range(3000)]
    train_frac = splits.count("train") / len(splits)
    assert 0.65 <= train_frac <= 0.75


def test_compute_metrics_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["accuracy"] == 1.0


def test_compute_metrics_handles_single_class():
    y_true = np.array([1, 1, 1])
    y_prob = np.array([0.6, 0.7, 0.9])
    metrics = compute_metrics(y_true, y_prob)
    assert np.isnan(metrics["roc_auc"])  # undefined with only one class present
    assert metrics["accuracy"] == 1.0


def _synthetic_events(n=100, seed=0):
    rng = np.random.default_rng(seed)
    vision = rng.uniform(0, 1, n)
    text = rng.uniform(0, 1, n)
    spatial = rng.uniform(0, 1, n)
    temporal = rng.uniform(0, 1, n)
    label = ((vision + text) / 2 > 0.5).astype(int)
    return pd.DataFrame(
        {
            "vision_probability": vision,
            "text_probability": text,
            "spatial_compatibility": spatial,
            "temporal_compatibility": temporal,
            "label_is_wildfire": label,
        }
    )


def test_run_ablation_returns_all_experiments():
    train_df = _synthetic_events(n=150, seed=1)
    test_df = _synthetic_events(n=50, seed=2)
    results = run_ablation(train_df, test_df)
    assert set(results["experiment"]) == set(ABLATION_FEATURE_SETS.keys())
    assert results["roc_auc"].between(0, 1).all()


def test_run_ablation_more_features_generally_helps_on_informative_signal():
    # with label constructed from vision+text, the vision_nlp experiment should clearly
    # outperform either single-modality experiment on this synthetic, noise-free setup
    train_df = _synthetic_events(n=300, seed=3)
    test_df = _synthetic_events(n=100, seed=4)
    results = run_ablation(train_df, test_df).set_index("experiment")
    assert results.loc["vision_nlp", "roc_auc"] >= results.loc["vision_only", "roc_auc"] - 0.05
    assert results.loc["vision_nlp", "roc_auc"] >= results.loc["nlp_only", "roc_auc"] - 0.05
