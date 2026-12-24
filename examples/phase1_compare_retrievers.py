"""Compare retrievers on SciFact. Add yours to ``build_retrievers``.

    uv run python examples/phase1_compare_retrievers.py                 # train split, for tuning
    uv run python examples/phase1_compare_retrievers.py --split test    # final numbers only
    uv run python examples/phase1_compare_retrievers.py --mlflow        # also save runs to data/mlflow.db

Browse saved runs with: uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db
A retriever may define ``params``, a dict of its settings, to make them sortable in MLflow.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from ai_playground.rag.baselines import WordOverlapRetriever
from ai_playground.rag.datasets import Document, load_scifact
from ai_playground.rag.evaluation import evaluate_retriever
from ai_playground.rag.retrieval import Retriever
from ai_playground.rag.tracking import DEFAULT_TRACKING_URI, log_report

SHOWN = ("recall@10", "recall@100", "mrr@10", "ndcg@10")


def build_retrievers(documents: Sequence[Document]) -> list[Retriever]:
    return [
        WordOverlapRetriever(documents),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--mlflow", nargs="?", const=DEFAULT_TRACKING_URI, metavar="URI",
                        help="save runs to MLflow: data/mlflow.db by default, or a server such as http://host:5000")
    args = parser.parse_args()
    if args.mlflow:
        sys.stdout.reconfigure(errors="replace")   # MLflow prints emoji, which crashes redirected output on Windows

    data = load_scifact(args.split)
    print(f"{data.name}/{data.split}: {len(data.corpus)} documents, {len(data.queries)} queries\n")
    print(f"{'':24}" + "".join(f"{name:>12}" for name in (*SHOWN, "p50 ms", "p95 ms")))
    for retriever in build_retrievers(list(data.corpus.values())):
        report = evaluate_retriever(retriever, data)
        relevance = "".join(f"{report.relevance.means[name]:12.4f}" for name in SHOWN)
        print(f"{report.retriever:24}{relevance}{report.latency_p50_ms:12.2f}{report.latency_p95_ms:12.2f}")
        if args.mlflow:
            log_report(report, getattr(retriever, "params", None), args.mlflow)


if __name__ == "__main__":
    main()
