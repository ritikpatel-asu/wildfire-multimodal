"""Loads YAML configs from the configs/ directory and resolves paths relative to the project root."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


@cache
def load_config(name: str) -> dict[str, Any]:
    """Load configs/{name}.yaml, e.g. load_config('vision')."""
    path = CONFIGS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No config file at {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_path: str) -> Path:
    """Resolve a path from a config file (given relative to project root) to an absolute Path."""
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_mlflow_tracking_uri() -> str:
    """SQLite-backed MLflow tracking store, rooted at the project directory.

    Newer MLflow versions deprecated the plain filesystem ('file:./mlruns') backend in favor of
    a database backend -- see configs/api.yaml.
    """
    uri = load_config("api")["mlflow_tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        # relative sqlite path -> make it absolute so it resolves the same regardless of cwd
        rel = uri[len("sqlite:///") :]
        return f"sqlite:///{(PROJECT_ROOT / rel).as_posix()}"
    return uri
