"""Train and evaluate the event-level fusion models: baseline weighted-sum, learned GBM, and the
6-way ablation study required by the project spec (section 14).

Usage:
    .venv/Scripts/python.exe -m src.fusion.train
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import PROJECT_ROOT, get_mlflow_tracking_uri, load_config
from src.evaluation.metrics import binary_classification_metrics as compute_metrics
from src.fusion.models import ALL_FEATURES, LearnedFusionModel, baseline_weighted_fusion

SPLIT_RATIOS = {"train": 0.7, "valid": 0.15, "test": 0.15}

# The 6 experiments required by project spec section 14 -- each is a distinct feature subset
# evaluated with the SAME simple, interpretable model (logistic regression) so that differences
# in outcome are attributable to information content, not model capacity.
ABLATION_FEATURE_SETS: dict[str, list[str]] = {
    "vision_only": ["vision_probability"],
    "nlp_only": ["text_probability"],
    "vision_nlp": ["vision_probability", "text_probability"],
    "vision_nlp_spatial": ["vision_probability", "text_probability", "spatial_compatibility"],
    "vision_nlp_temporal": ["vision_probability", "text_probability", "temporal_compatibility"],
    "vision_nlp_spatial_temporal": [
        "vision_probability", "text_probability", "spatial_compatibility", "temporal_compatibility",
    ],
}


def assign_split(event_id: str, seed: int = 42) -> str:
    h = hashlib.sha256(f"{seed}:{event_id}".encode()).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    cumulative = 0.0
    for split, ratio in SPLIT_RATIOS.items():
        cumulative += ratio
        if frac < cumulative:
            return split
    return list(SPLIT_RATIOS.keys())[-1]


def run_ablation(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y_train = train_df["label_is_wildfire"].astype(int)
    y_test = test_df["label_is_wildfire"].astype(int)

    for name, features in ABLATION_FEATURE_SETS.items():
        X_train = train_df[features].fillna(0.0)
        X_test = test_df[features].fillna(0.0)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test.to_numpy(), probs)
        rows.append({"experiment": name, "n_features": len(features), **metrics})

    return pd.DataFrame(rows)


def main() -> None:
    events_path = PROJECT_ROOT / "data" / "processed" / "fusion_events.parquet"
    df = pd.read_parquet(events_path)
    df["split"] = df["event_id"].apply(assign_split)

    train_df = df[df["split"] == "train"]
    valid_df = df[df["split"] == "valid"]
    test_df = df[df["split"] == "test"]
    print(f"split sizes: train={len(train_df)} valid={len(valid_df)} test={len(test_df)}")
    print(f"positive rate: train={train_df['label_is_wildfire'].mean():.2f} "
          f"valid={valid_df['label_is_wildfire'].mean():.2f} test={test_df['label_is_wildfire'].mean():.2f}")

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    mlflow.set_experiment(load_config("fusion")["mlflow_experiment"])

    with mlflow.start_run(run_name="fusion_baseline_vs_learned"):
        # --- baseline: fixed weighted sum, no training ---
        baseline_test_scores = baseline_weighted_fusion(test_df)
        baseline_metrics = compute_metrics(test_df["label_is_wildfire"].astype(int).to_numpy(), baseline_test_scores)
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in baseline_metrics.items()})
        print("\nBASELINE (weighted sum) test metrics:", baseline_metrics)

        # --- learned: GBM on all features ---
        learned = LearnedFusionModel(features=ALL_FEATURES)
        learned.fit(train_df, train_df["label_is_wildfire"].astype(int))
        learned_test_scores = learned.predict_proba(test_df)
        learned_metrics = compute_metrics(test_df["label_is_wildfire"].astype(int).to_numpy(), learned_test_scores)
        mlflow.log_metrics({f"learned_test_{k}": v for k, v in learned_metrics.items()})
        print("LEARNED (GBM) test metrics:", learned_metrics)
        print("feature importances:", learned.feature_importances())

        checkpoint_dir = PROJECT_ROOT / load_config("fusion")["checkpoint_dir"]
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        learned.save(checkpoint_dir / "learned_fusion.joblib")
        mlflow.log_artifact(str(checkpoint_dir / "learned_fusion.joblib"))

        # --- ablation study (train on train+valid to keep test held out consistently) ---
        ablation_train = pd.concat([train_df, valid_df])
        ablation_results = run_ablation(ablation_train, test_df)
        ablation_results["subset"] = "all_events"
        print("\nABLATION STUDY (all events):\n", ablation_results.to_string(index=False))

        # --- the actual research question: does corroboration help when vision is UNCERTAIN? ---
        # (see src/fusion/attach_vision_evidence.py's apply_vision_uncertainty) -- trained on the
        # full ablation_train set (so the model sees both clear and uncertain examples) but
        # evaluated ONLY on the subset of the test set where vision was degraded.
        uncertain_test = test_df[test_df["vision_uncertain"]]
        if len(uncertain_test) >= 5 and uncertain_test["label_is_wildfire"].nunique() > 1:
            uncertain_results = run_ablation(ablation_train, uncertain_test)
            uncertain_results["subset"] = "vision_uncertain_only"
            print(
                f"\nABLATION STUDY (vision-uncertain subset only, n={len(uncertain_test)}):\n",
                uncertain_results.to_string(index=False),
            )
            ablation_results = pd.concat([ablation_results, uncertain_results], ignore_index=True)
        else:
            print(f"\nskipping vision-uncertain ablation subset: only {len(uncertain_test)} eligible test events")

        ablation_path = checkpoint_dir / "ablation_results.csv"
        ablation_results.to_csv(ablation_path, index=False)
        mlflow.log_artifact(str(ablation_path))
        for _, row in ablation_results.iterrows():
            for metric in ("roc_auc", "pr_auc", "f1", "accuracy"):
                mlflow.log_metric(f"ablation_{row['subset']}_{row['experiment']}_{metric}", row[metric])

        cm = confusion_matrix(test_df["label_is_wildfire"].astype(int), (learned_test_scores >= 0.5).astype(int))
        np.save(checkpoint_dir / "learned_fusion_confusion_matrix.npy", cm)

        test_df_out = test_df.copy()
        test_df_out["baseline_score"] = baseline_test_scores
        test_df_out["learned_score"] = learned_test_scores
        test_df_out.to_parquet(checkpoint_dir / "fusion_test_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
