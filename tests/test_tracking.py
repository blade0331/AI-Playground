"""MLflow logging, against a temporary SQLite store."""

import sys

import pytest

from ai_playground.rag.evaluation import RetrievalReport
from ai_playground.rag.metrics import evaluate
from ai_playground.rag.tracking import log_report

REPORT = RetrievalReport("bm25", "toy", "train", evaluate({"q1": ["a"]}, {"q1": {"a": 1}}, ks=[10]), 1.5, 2.5)


def test_logs_settings_and_metrics_to_a_per_split_experiment(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_id = log_report(REPORT, {"k1": 1.2}, uri)

    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert client.get_experiment(run.info.experiment_id).name == "toy-train"
    assert run.info.run_name == "bm25"
    assert run.info.status == "FINISHED"
    assert run.data.params == {"retriever": "bm25", "k1": "1.2"}
    assert run.data.metrics["recall_at_10"] == 1.0
    assert run.data.metrics["latency_p95_ms"] == 2.5


def test_missing_mlflow_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(RuntimeError, match="uv sync"):
        log_report(REPORT)
