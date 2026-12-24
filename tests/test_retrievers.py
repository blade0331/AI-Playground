"""The checks every retriever must pass. Add yours to ``RETRIEVERS`` and run this file."""

import pytest

from ai_playground.rag.baselines import WordOverlapRetriever
from ai_playground.rag.datasets import Document
from ai_playground.rag.evaluation import check_hits
from ai_playground.rag.retrieval import Retriever

DOCUMENTS = [
    Document("d1", "Vitamin D", "Vitamin D deficiency weakens bones."),
    Document("d2", "Sleep", "Poor sleep raises blood pressure."),
    Document("d3", "Exercise", "Exercise lowers blood pressure and strengthens bones."),
    Document("d4", "Sleep copy", "Poor sleep raises blood pressure."),
    Document("d5", "", "Zebrafish regenerate heart tissue."),
]

# Each entry builds a retriever from a list of documents.
RETRIEVERS = {
    "word-overlap": WordOverlapRetriever,
}


@pytest.fixture(params=RETRIEVERS.values(), ids=RETRIEVERS.keys())
def retriever(request):
    return request.param(DOCUMENTS)


def test_has_the_retriever_interface(retriever):
    assert isinstance(retriever, Retriever)
    assert retriever.name


@pytest.mark.parametrize("query", ["blood pressure", "sleep sleep sleep", "BONES!", "qwxyz", "?!"])
@pytest.mark.parametrize("k", [1, 2, 100])
def test_results_are_valid_for_any_query_and_k(retriever, query, k):
    check_hits(retriever.search(query, k), k, {document.id for document in DOCUMENTS})


@pytest.mark.parametrize("query, expected", [
    ("zebrafish heart", "d5"),
    ("vitamin D deficiency", "d1"),   # "Vitamin" appears in the title and the body
])
def test_finds_the_obvious_document_first(retriever, query, expected):
    assert retriever.search(query, 3)[0].doc_id == expected


def test_a_smaller_k_is_a_prefix_of_a_larger_one(retriever):
    assert list(retriever.search("blood pressure", 5))[:2] == list(retriever.search("blood pressure", 2))


def test_searching_does_not_change_later_results(retriever):
    first = list(retriever.search("blood pressure", 5))
    retriever.search("vitamin", 5)
    assert list(retriever.search("blood pressure", 5)) == first


def test_k_below_one_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("sleep", 0)
