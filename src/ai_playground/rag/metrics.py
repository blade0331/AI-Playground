"""Retrieval metrics with fixed conventions, so every retriever is scored the same way.

- A document is relevant when its grade is above 0. Unjudged documents count as not relevant.
- Precision@K divides by K even when fewer than K documents were returned.
- MRR is cut off at K: a first relevant document below rank K scores 0.
- nDCG uses the grade as the gain and log2(rank + 1) as the discount (as trec_eval does).
- Means cover every judged query. A query missing from the run scores 0; leaving it out
  would reward a retriever for returning nothing on hard queries.
- Equal scores are ordered by document id, so results do not depend on index order.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ai_playground.rag.datasets import Qrels

Run = Mapping[str, Sequence[str]]   # query id -> document ids, best first
DEFAULT_KS = (1, 5, 10, 100)


@dataclass(frozen=True)
class EvaluationResult:
    """Metric names look like ``recall@10``. ``per_query`` supports error analysis."""

    means: dict[str, float]
    per_query: dict[str, dict[str, float]]
    missing_queries: tuple[str, ...]   # judged but absent from the run; scored 0


def rank_by_score(scores: Mapping[str, float], k: int) -> list[str]:
    """Top ``k`` document ids: highest score first, ties by ascending id."""
    _check_k(k)
    if any(math.isnan(score) for score in scores.values()):
        raise ValueError("scores must not contain NaN: it has no defined order")
    return heapq.nsmallest(k, scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def recall_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    return _hits(ranking, judged, k) / len(_relevant(judged))


def precision_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    return _hits(ranking, judged, k) / k


def reciprocal_rank_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    _check(ranking, k)
    relevant = _relevant(judged)
    return next((1 / rank for rank, doc_id in enumerate(ranking[:k], start=1) if doc_id in relevant), 0.0)


def ndcg_at_k(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> float:
    _check(ranking, k)
    relevant = _relevant(judged)
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return _dcg([relevant.get(doc_id, 0) for doc_id in ranking[:k]]) / _dcg(ideal)


def evaluate(run: Run, qrels: Qrels, ks: Sequence[int] = DEFAULT_KS) -> EvaluationResult:
    """Score ``run`` against ``qrels``.

    Retrieve at least ``max(ks)`` documents per query. A shorter ranking is legal, since a
    retriever may match fewer, but it understates the metrics at larger K.
    """
    if not qrels:
        raise ValueError("qrels must not be empty")
    if not ks:
        raise ValueError("ks must not be empty")
    if unknown := run.keys() - qrels.keys():
        raise ValueError(f"run has {len(unknown)} queries without judgments, e.g. {min(unknown)!r}; wrong split?")

    metrics = {"recall": recall_at_k, "precision": precision_at_k, "mrr": reciprocal_rank_at_k, "ndcg": ndcg_at_k}
    per_query = {
        query_id: {f"{name}@{k}": metric(run.get(query_id, ()), judged, k) for name, metric in metrics.items() for k in ks}
        for query_id, judged in qrels.items()
    }
    names = next(iter(per_query.values()))
    means = {name: math.fsum(scores[name] for scores in per_query.values()) / len(per_query) for name in names}
    return EvaluationResult(means, per_query, tuple(query_id for query_id in qrels if query_id not in run))


def _hits(ranking: Sequence[str], judged: Mapping[str, int], k: int) -> int:
    _check(ranking, k)
    relevant = _relevant(judged)
    return sum(doc_id in relevant for doc_id in ranking[:k])


def _dcg(gains: Sequence[int]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def _relevant(judged: Mapping[str, int]) -> dict[str, int]:
    relevant = {doc_id: grade for doc_id, grade in judged.items() if grade > 0}
    if not relevant:
        raise ValueError("a query needs at least one relevant document; recall and nDCG are undefined without one")
    return relevant


def _check(ranking: Sequence[str], k: int) -> None:
    _check_k(k)
    if isinstance(ranking, str):
        raise TypeError("ranking must be a sequence of document ids, not a single string")
    if len(set(ranking)) != len(ranking):
        raise ValueError("ranking contains duplicate documents, which would count a hit twice")


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")
