"""Load SciFact and score two reference rankings: the metrics' ceiling and a random floor.

    uv run python examples/phase1_dataset_and_metrics.py --split train

Any real retriever should land between the two. The oracle's Precision@10 is far below 1
because most SciFact queries have a single relevant document, so compare retrievers on
recall and nDCG, not precision.
"""
from __future__ import annotations

import argparse
import random

from ai_playground.rag.datasets import load_scifact
from ai_playground.rag.metrics import evaluate, rank_by_score

SHOWN = ("recall@10", "recall@100", "precision@10", "mrr@10", "ndcg@10")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "test"), default="train", help="tune on train, report on test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = load_scifact(args.split)
    judgments = sum(len(judged) for judged in data.qrels.values())
    print(f"{data.name}/{data.split}: {len(data.corpus)} documents, {len(data.queries)} queries, {judgments} judgments\n")

    rng, doc_ids = random.Random(args.seed), list(data.corpus)
    runs = {
        "oracle": {query_id: rank_by_score(judged, 100) for query_id, judged in data.qrels.items()},
        "random": {query_id: rng.sample(doc_ids, 100) for query_id in data.queries},
    }
    print(f"{'':8}" + "".join(f"{name:>14}" for name in SHOWN))
    for label, run in runs.items():
        means = evaluate(run, data.qrels).means
        print(f"{label:8}" + "".join(f"{means[name]:14.4f}" for name in SHOWN))


if __name__ == "__main__":
    main()
