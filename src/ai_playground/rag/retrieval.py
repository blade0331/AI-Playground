"""The interface every retriever implements.

It covers searching only. How an index is built or loaded belongs to each retriever's
constructor, so in-memory, on-disk, and combined (hybrid) retrievers are interchangeable.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

from ai_playground.rag.metrics import rank_by_score


class SearchHit(NamedTuple):
    doc_id: str
    score: float   # higher is better; comparable only within one retriever


@runtime_checkable
class Retriever(Protocol):
    """Finds documents for a query.

    ``search`` returns at most ``k`` hits, best first, ties by ascending document id, with
    no duplicates and finite scores. It may return fewer when fewer match, and raises
    ``ValueError`` when ``k`` is below 1. ``top_hits`` takes care of all of this.
    """

    name: str   # shown in comparison tables; include settings that matter, e.g. "bm25 k1=1.2 b=0.75"

    def search(self, query: str, k: int) -> Sequence[SearchHit]: ...


def top_hits(scores: Mapping[str, float], k: int) -> list[SearchHit]:
    """Turn document scores into a valid ``search`` result."""
    return [SearchHit(doc_id, float(scores[doc_id])) for doc_id in rank_by_score(scores, k)]
