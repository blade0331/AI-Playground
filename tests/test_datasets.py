"""Dataset loading: cleanup, and strict failures that name the bad row."""

import json

import pytest

from ai_playground.rag.datasets import (
    _SCIFACT_DIR,
    DatasetError,
    Document,
    Query,
    RetrievalDataset,
    clean_text,
    load_scifact,
)

DOCS = [
    {"_id": "d1", "title": "First", "text": "p &lt; 0.05", "metadata": {"year": 2020}},
    {"_id": "d2", "title": "", "text": "Second body"},
]
QUERIES = [
    {"_id": "q1", "text": "one", "metadata": {"d1": [{"label": "SUPPORT"}]}},
    {"_id": "q2", "text": "two"},
]
HEADER = "query-id\tcorpus-id\tscore\n"


@pytest.fixture
def write(tmp_path):
    """Write a small BEIR folder; pass a replacement for whichever file is under test."""
    def _write(docs=None, queries=None, qrels=HEADER + "q1\td1\t1\n"):
        for name, rows in (("corpus", docs or DOCS), ("queries", queries or QUERIES)):
            lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
            (tmp_path / f"{name}.jsonl").write_text("\n".join(lines), encoding="utf-8")
        (tmp_path / "qrels").mkdir(exist_ok=True)
        (tmp_path / "qrels" / "test.tsv").write_text(qrels, encoding="utf-8")
        return tmp_path
    return _write


@pytest.mark.parametrize("raw, expected", [
    ("a  b\n\tc\u00a0d ", "a b c d"),
    ("p &lt; 0.05 &#38; up", "p < 0.05 & up"),
    ("AT&T &notit", "AT&T &notit"),            # no semicolon: not an entity
    ("inter\u00adnational\u200b", "international"),
    ("a\x94b", "a b"),
    ("e\u0301", "\u00e9"),
    ("10\u2075 cells", "10\u2075 cells"),      # NFKC would make this 105
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_loads_cleaned_documents_and_only_judged_queries(write):
    data = load_scifact("test", write())
    assert data.corpus["d1"] == Document("d1", "First", "p < 0.05", {"year": 2020, "source": "scifact"})
    assert data.corpus["d1"].full_text == "First\np < 0.05"
    assert data.corpus["d2"].full_text == "Second body"
    assert data.queries == {"q1": Query("q1", "one")}
    assert data.qrels == {"q1": {"d1": 1}}


def test_query_metadata_with_gold_ids_is_not_exposed(write):
    assert not hasattr(load_scifact("test", write()).queries["q1"], "metadata")


@pytest.mark.parametrize("files, message", [
    ({"docs": [DOCS[0], "{broken"]}, r"corpus\.jsonl:2: invalid JSON"),
    ({"docs": ["[]"]}, r"corpus\.jsonl:1: expected a JSON object"),
    ({"docs": [DOCS[0], DOCS[0]]}, r"corpus\.jsonl:2: duplicate id 'd1'"),
    ({"docs": [{"_id": 7, "text": "x"}]}, r"'_id' must be"),
    ({"docs": [{"_id": "d1", "text": " \u200b "}]}, r"'text' must be"),
    ({"docs": [{"_id": "d1", "text": "x", "title": None}]}, r"'title' must be"),
    ({"queries": [{"_id": "q1"}]}, r"queries\.jsonl:1: 'text' must be"),
    ({"qrels": "q1\td1\t1\n"}, r"test\.tsv:1: expected the header"),
    ({"qrels": HEADER + "q1\td1\n"}, r"test\.tsv:2: expected query id"),
    ({"qrels": HEADER + "q1\td1\thigh\n"}, r"test\.tsv:2: expected query id"),
    ({"qrels": HEADER + "q1\td1\t-1\n"}, r"must not be negative"),
    ({"qrels": HEADER + "q9\td1\t1\n"}, r"unknown query 'q9'"),
    ({"qrels": HEADER + "q1\td1\t1\nq1\td9\t1\n"}, r"test\.tsv:3: unknown document 'd9'"),
    ({"qrels": HEADER + "q1\td1\t1\nq1\td1\t1\n"}, r"test\.tsv:3: duplicate judgment"),
    ({"qrels": HEADER + "q1\td1\t0\n"}, r"no relevant document"),
    ({"qrels": HEADER}, r"must not be empty"),
])
def test_bad_rows_are_rejected_with_their_location(write, files, message):
    with pytest.raises(DatasetError, match=message):
        load_scifact("test", write(**files))


def test_missing_files_say_where_to_download(tmp_path):
    with pytest.raises(DatasetError, match="Download https://"):
        load_scifact("test", tmp_path)


def test_datasets_built_in_code_are_checked_too():
    corpus = {"d1": Document("d1", "", "x")}
    with pytest.raises(DatasetError, match="queries and qrels differ"):
        RetrievalDataset("x", "test", corpus, {"q1": Query("q1", "x")}, {"q2": {"d1": 1}})
    with pytest.raises(DatasetError, match="unknown document"):
        RetrievalDataset("x", "test", corpus, {"q1": Query("q1", "x")}, {"q1": {"d2": 1}})


@pytest.mark.skipif(not _SCIFACT_DIR.is_dir(), reason="SciFact is not downloaded")
def test_real_scifact_has_the_expected_shape():
    train, test = load_scifact("train"), load_scifact("test")
    assert len(train.corpus) == len(test.corpus) == 5183
    assert (len(train.queries), len(test.queries)) == (809, 300)
    assert (sum(map(len, train.qrels.values())), sum(map(len, test.qrels.values()))) == (919, 339)
    assert not train.queries.keys() & test.queries.keys()
