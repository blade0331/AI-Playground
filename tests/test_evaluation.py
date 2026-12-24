"""The evaluation runner: scoring, and rejecting retrievers that break the contract."""

import math

import pytest

from ai_playground.rag.datasets import Document, Query, RetrievalDataset
from ai_playground.rag.evaluation import RetrieverContractError, evaluate_retriever
from ai_playground.rag.retrieval import SearchHit, top_hits

DATASET = RetrievalDataset(
    "toy", "test",
    corpus={doc_id: Document(doc_id, "", "text") for doc_id in ("a", "b", "c")},
    queries={"q1": Query("q1", "first"), "q2": Query("q2", "second")},
    qrels={"q1": {"a": 1}, "q2": {"b": 1}},
)


class Scripted:
    """Returns fixed hits per query text and records the calls."""

    name = "scripted"

    def __init__(self, hits):
        self.hits, self.calls = hits, []

    def search(self, query, k):
        self.calls.append((query, k))
        return self.hits.get(query, [])


def test_reports_relevance_and_latency():
    retriever = Scripted({"first": [SearchHit("a", 2.0)], "second": [SearchHit("c", 2.0), SearchHit("b", 1.0)]})
    report = evaluate_retriever(retriever, DATASET, ks=[1, 3])
    assert (report.retriever, report.dataset, report.split) == ("scripted", "toy", "test")
    assert report.relevance.means["recall@1"] == 0.5
    assert report.relevance.means["mrr@3"] == 0.75
    assert 0 <= report.latency_p50_ms <= report.latency_p95_ms
    assert retriever.calls == [("first", 3), ("first", 3), ("second", 3)]   # the first call is the warm-up


def test_a_query_with_no_hits_scores_zero():
    report = evaluate_retriever(Scripted({"first": [SearchHit("a", 1.0)]}), DATASET, ks=[1])
    assert report.relevance.means["recall@1"] == 0.5


@pytest.mark.parametrize("hits, message", [
    ([SearchHit("a", 3), SearchHit("b", 2), SearchHit("c", 1)], "3 hits for k=2"),
    ([SearchHit("a", 2), SearchHit("a", 1)], "twice"),
    ([SearchHit("0", 1)], "unknown document '0'"),
    ([SearchHit("a", math.nan)], "nan"),
    ([SearchHit("a", 1), SearchHit("b", 2)], "not ordered"),
    ([SearchHit("b", 1), SearchHit("a", 1)], "not ordered"),
])
def test_contract_violations_name_the_retriever_and_query(hits, message):
    with pytest.raises(RetrieverContractError, match=f"scripted, query 'q1': .*{message}"):
        evaluate_retriever(Scripted({"first": hits}), DATASET, ks=[2])


def test_retriever_errors_are_not_scored_as_misses():
    class Broken:
        name = "broken"

        def search(self, query, k):
            raise RuntimeError("index not loaded")

    with pytest.raises(RuntimeError, match="index not loaded"):
        evaluate_retriever(Broken(), DATASET)


def test_empty_ks_is_rejected():
    with pytest.raises(ValueError, match="ks"):
        evaluate_retriever(Scripted({}), DATASET, ks=[])


def test_top_hits_orders_and_limits():
    assert top_hits({"b": 1, "a": 1, "c": 5}, 2) == [SearchHit("c", 5.0), SearchHit("a", 1.0)]
