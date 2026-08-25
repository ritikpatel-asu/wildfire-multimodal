"""Loads precomputed artifacts (events, ablation results, MLflow run metrics) once and caches
them in memory -- the API never re-runs training or the feature pipeline, it only reads what
the offline pipeline (src/etl, src/vision, src/nlp, src/fusion) already produced.
"""

from __future__ import annotations

from functools import lru_cache

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.config import PROJECT_ROOT, get_mlflow_tracking_uri, load_config
from src.fusion.models import LearnedFusionModel


@lru_cache(maxsize=1)
def get_fusion_events() -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "processed" / "fusion_events.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def get_ablation_results() -> pd.DataFrame:
    path = PROJECT_ROOT / load_config("fusion")["checkpoint_dir"] / "ablation_results.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def get_fusion_model() -> LearnedFusionModel | None:
    path = PROJECT_ROOT / load_config("fusion")["checkpoint_dir"] / "learned_fusion.joblib"
    if not path.exists():
        return None
    return LearnedFusionModel.load(path)


@lru_cache(maxsize=1)
def get_vision_quality_report() -> dict:
    import json

    path = PROJECT_ROOT / "data" / "interim" / "vision_data_quality_report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_vision_leakage_report() -> dict:
    import json

    path = PROJECT_ROOT / "data" / "interim" / "vision_leakage_report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _latest_run_metrics(experiment_name: str) -> dict | None:
    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id], order_by=["start_time DESC"], max_results=1
    )
    if not runs:
        return None
    run = runs[0]
    return {
        "run_id": run.info.run_id,
        "run_name": run.data.tags.get("mlflow.runName"),
        "start_time": run.info.start_time,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
    }


def get_model_performance_summary() -> dict:
    return {
        "vision": _latest_run_metrics(load_config("vision")["mlflow_experiment"]),
        "nlp": _latest_run_metrics(load_config("nlp")["mlflow_experiment"]),
        "fusion": _latest_run_metrics(load_config("fusion")["mlflow_experiment"]),
    }


def list_mlflow_runs(limit: int = 50) -> list[dict]:
    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    client = MlflowClient()
    all_runs = []
    for exp in client.search_experiments():
        runs = client.search_runs(experiment_ids=[exp.experiment_id], order_by=["start_time DESC"], max_results=limit)
        for run in runs:
            all_runs.append(
                {
                    "experiment_name": exp.name,
                    "run_id": run.info.run_id,
                    "run_name": run.data.tags.get("mlflow.runName"),
                    "status": run.info.status,
                    "start_time": run.info.start_time,
                    "metrics": dict(run.data.metrics),
                    "params": dict(run.data.params),
                }
            )
    all_runs.sort(key=lambda r: r["start_time"], reverse=True)
    return all_runs[:limit]
