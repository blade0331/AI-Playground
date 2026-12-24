"""The simplest retriever that works: a floor for real ones to beat, and a template to copy."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from ai_playground.rag.datasets import Document
from ai_playground.rag.retrieval import SearchHit, top_hits

_WORD = re.compile(r"\w+")


class WordOverlapRetriever:
    """Scores a document by how many distinct query words it contains.

    Rare and common words count the same, and long documents have an unfair advantage.
    """

    name = "word-overlap"

    def __init__(self, documents: Iterable[Document]):
        self._postings: defaultdict[str, list[str]] = defaultdict(list)   # word -> ids of documents containing it
        for document in documents:
            for word in _words(document.full_text):
                self._postings[word].append(document.id)

    def search(self, query: str, k: int) -> list[SearchHit]:
        scores: Counter[str] = Counter()
        for word in _words(query):
            scores.update(self._postings.get(word, ()))
        return top_hits(scores, k)


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))
