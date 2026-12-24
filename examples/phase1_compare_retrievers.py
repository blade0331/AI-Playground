"""Compare retrievers on SciFact. Add yours to ``build_retrievers``.

    uv run python examples/phase1_compare_retrievers.py                 # train split, for tuning
    uv run python examples/phase1_compare_retrievers.py --split test    # final numbers only
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence

from ai_playground.rag.baselines import WordOverlapRetriever
from ai_playground.rag.datasets import Document, load_scifact
from ai_playground.rag.evaluation import evaluate_retriever
from ai_playground.rag.retrieval import Retriever

SHOWN = ("recall@10", "recall@100", "mrr@10", "ndcg@10")


def build_retrievers(documents: Sequence[Document]) -> list[Retriever]:
    return [
        WordOverlapRetriever(documents),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    args = parser.parse_args()

    data = load_scifact(args.split)
    print(f"{data.name}/{data.split}: {len(data.corpus)} documents, {len(data.queries)} queries\n")
    print(f"{'':24}" + "".join(f"{name:>12}" for name in (*SHOWN, "p50 ms", "p95 ms")))
    for retriever in build_retrievers(list(data.corpus.values())):
        report = evaluate_retriever(retriever, data)
        relevance = "".join(f"{report.relevance.means[name]:12.4f}" for name in SHOWN)
        print(f"{report.retriever:24}{relevance}{report.latency_p50_ms:12.2f}{report.latency_p95_ms:12.2f}")


if __name__ == "__main__":
    main()
