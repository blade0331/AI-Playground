"""Run any ``Retriever`` over a dataset and report relevance and latency."""
from __future__ import annotations

import math
import time
from collections.abc import Container, Sequence
from dataclasses import dataclass

import numpy as np

from ai_playground.rag.datasets import RetrievalDataset
from ai_playground.rag.metrics import DEFAULT_KS, EvaluationResult, evaluate
from ai_playground.rag.retrieval import Retriever, SearchHit


class RetrieverContractError(ValueError):
    """A retriever returned a result that breaks the ``Retriever`` contract."""


@dataclass(frozen=True)
class RetrievalReport:
    retriever: str
    dataset: str
    split: str
    relevance: EvaluationResult
    latency_p50_ms: float
    latency_p95_ms: float


def evaluate_retriever(
    retriever: Retriever, dataset: RetrievalDataset, ks: Sequence[int] = DEFAULT_KS
) -> RetrievalReport:
    """Search every query once, one at a time, retrieving ``max(ks)`` documents.

    Latency covers ``search`` only, including any query embedding, and not index building.
    One untimed search runs first so lazy setup does not distort p95. An error from the
    retriever is raised, not scored as a miss.
    """
    if not ks:
        raise ValueError("ks must not be empty")
    k = max(ks)
    retriever.search(next(iter(dataset.queries.values())).text, k)

    run: dict[str, list[str]] = {}
    latencies: list[float] = []
    for query in dataset.queries.values():
        start = time.perf_counter()
        hits = retriever.search(query.text, k)
        latencies.append((time.perf_counter() - start) * 1000)
        try:
            check_hits(hits, k, dataset.corpus)
        except RetrieverContractError as exc:
            raise RetrieverContractError(f"{retriever.name}, query {query.id!r}: {exc}") from exc
        run[query.id] = [hit.doc_id for hit in hits]

    p50, p95 = np.percentile(latencies, [50, 95])
    return RetrievalReport(
        retriever.name, dataset.name, dataset.split, evaluate(run, dataset.qrels, ks), float(p50), float(p95)
    )


def check_hits(hits: Sequence[SearchHit], k: int, known_ids: Container[str]) -> None:
    """Catch the mistakes that would otherwise show up only as slightly wrong scores."""
    if len(hits) > k:
        raise RetrieverContractError(f"returned {len(hits)} hits for k={k}")
    if len({hit.doc_id for hit in hits}) != len(hits):
        raise RetrieverContractError("returned a document twice")
    for hit in hits:
        if hit.doc_id not in known_ids:
            raise RetrieverContractError(f"returned unknown document {hit.doc_id!r}; a row number instead of an id?")
        if not math.isfinite(hit.score):
            raise RetrieverContractError(f"score for {hit.doc_id!r} is {hit.score}")
    if list(hits) != sorted(hits, key=lambda hit: (-hit.score, hit.doc_id)):
        raise RetrieverContractError("hits are not ordered by descending score, then ascending id; use top_hits()")
