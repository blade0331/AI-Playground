"""Metrics checked against values worked out by hand."""

import math

import pytest

from ai_playground.rag.metrics import (
    evaluate,
    ndcg_at_k,
    precision_at_k,
    rank_by_score,
    recall_at_k,
    reciprocal_rank_at_k,
)

# Relevant: a, b, c. Found at ranks 2 (a) and 4 (b); c is never returned.
RANKING = ["x", "a", "y", "b", "z"]
JUDGED = {"a": 1, "b": 1, "c": 1, "x": 0}


@pytest.mark.parametrize("metric, k, expected", [
    (recall_at_k, 1, 0), (recall_at_k, 2, 1 / 3), (recall_at_k, 5, 2 / 3),
    (precision_at_k, 2, 1 / 2), (precision_at_k, 5, 2 / 5),
    (precision_at_k, 10, 2 / 10),                       # 5 returned, still divided by 10
    (reciprocal_rank_at_k, 5, 1 / 2), (reciprocal_rank_at_k, 1, 0),
    # DCG = 1/log2(3) + 1/log2(5) = 1.061606; ideal = 1 + 1/log2(3) + 1/log2(4) = 2.130930
    (ndcg_at_k, 5, 0.498189),
])
def test_binary_metrics(metric, k, expected):
    assert metric(RANKING, JUDGED, k) == pytest.approx(expected, abs=1e-6)


def test_ndcg_uses_grades_as_linear_gain():
    # DCG = 1 + 3/log2(3) = 2.892789; ideal = 3 + 1/log2(3) = 3.630930
    assert ndcg_at_k(["low", "high"], {"high": 3, "low": 1}, 10) == pytest.approx(0.796708, abs=1e-6)


def test_ideal_ndcg_is_cut_off_at_k():
    """With more relevant documents than K, a perfect top K must still score 1."""
    judged = {doc_id: 1 for doc_id in "abcde"}
    assert ndcg_at_k(["a", "b"], judged, 2) == 1
    assert recall_at_k(["a", "b"], judged, 2) == pytest.approx(2 / 5)


def test_empty_ranking_scores_zero():
    for metric in (recall_at_k, precision_at_k, reciprocal_rank_at_k, ndcg_at_k):
        assert metric([], JUDGED, 10) == 0


def test_means_include_queries_the_retriever_missed():
    result = evaluate({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}}, ks=[1])
    assert result.means == {"recall@1": 0.5, "precision@1": 0.5, "mrr@1": 0.5, "ndcg@1": 0.5}
    assert result.missing_queries == ("q2",)
    assert result.per_query["q2"]["recall@1"] == 0


def test_ties_break_by_id_whatever_the_input_order():
    scores = {"b": 1.0, "c": 2.0, "a": 1.0}
    assert rank_by_score(scores, 3) == ["c", "a", "b"]
    assert rank_by_score(dict(reversed(scores.items())), 2) == ["c", "a"]


@pytest.mark.parametrize("call, message", [
    (lambda: recall_at_k(["a", "a"], JUDGED, 5), "duplicate"),
    (lambda: recall_at_k(["a"], JUDGED, 0), "at least 1"),
    (lambda: recall_at_k(["a"], {"a": 0}, 5), "at least one relevant"),
    (lambda: rank_by_score({"a": math.nan}, 1), "NaN"),
    (lambda: rank_by_score({"a": 1.0}, 0), "at least 1"),
    (lambda: evaluate({"other": ["a"]}, {"q1": {"a": 1}}), "wrong split"),
    (lambda: evaluate({}, {}), "qrels must not be empty"),
    (lambda: evaluate({}, {"q1": {"a": 1}}, ks=[]), "ks must not be empty"),
])
def test_misuse_is_rejected(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_a_single_string_is_not_a_ranking():
    with pytest.raises(TypeError):
        recall_at_k("abc", {"a": 1}, 3)
