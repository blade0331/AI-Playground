"""Record evaluation reports in MLflow.

MLflow is a dev dependency, imported only when a report is logged.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ai_playground.rag.evaluation import RetrievalReport

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACKING_URI = f"sqlite:///{(_PROJECT_ROOT / 'data' / 'mlflow.db').as_posix()}"


def log_report(
    report: RetrievalReport, params: Mapping[str, Any] | None = None, tracking_uri: str = DEFAULT_TRACKING_URI
) -> str:
    """Log one report as an MLflow run and return the run id.

    Each split gets its own experiment (``scifact-train``, ``scifact-test``), so tuning runs
    and final results never share a table. ``tracking_uri`` is a SQLite file or a server URL.
    """
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")   # read when mlflow is imported
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("Experiment tracking needs MLflow; run `uv sync` to install the dev dependencies.") from exc

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(f"{report.dataset}-{report.split}")
    metrics = {name.replace("@", "_at_"): value for name, value in report.relevance.means.items()}   # MLflow rejects "@"
    metrics |= {"latency_p50_ms": report.latency_p50_ms, "latency_p95_ms": report.latency_p95_ms}
    with mlflow.start_run(run_name=report.retriever, tags=_git_tags()) as run:
        mlflow.log_params({"retriever": report.retriever, **(params or {})})
        mlflow.log_metrics(metrics)
    return run.info.run_id


def _git_tags() -> dict[str, str]:
    """The code version behind a result. ``git_dirty`` marks runs the commit alone cannot reproduce."""
    try:
        commit, status = (
            subprocess.run(["git", *args], cwd=_PROJECT_ROOT, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
            for args in (("rev-parse", "HEAD"), ("status", "--porcelain"))
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"git_commit": commit, "git_dirty": str(bool(status)).lower()}
