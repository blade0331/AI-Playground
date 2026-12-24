"""Retrieval datasets in one corpus/queries/qrels shape, with a BEIR SciFact loader.

Loading is strict: a malformed row or a judgment that points nowhere raises
``DatasetError`` naming the file and line. Skipping bad rows would quietly change
the scores of every later experiment.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Split = Literal["train", "test"]
Qrels = Mapping[str, Mapping[str, int]]   # query id -> document id -> relevance grade

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
_SCIFACT_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "beir" / "scifact"
_QRELS_HEADER = ["query-id", "corpus-id", "score"]

_ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);")
_INVISIBLE = re.compile("[\u00ad\u200b\u200e\u200f\u2060\ufeff]")   # soft hyphen, zero-width, direction marks
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE = re.compile(r"\s+")


class DatasetError(ValueError):
    """A dataset is missing, malformed, or inconsistent."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Title and body together: what every retriever should index, so comparisons are fair."""
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass(frozen=True)
class Query:
    id: str
    text: str


@dataclass(frozen=True)
class RetrievalDataset:
    """A corpus with the judged queries of one split. Checked for consistency on creation."""

    name: str
    split: str
    corpus: Mapping[str, Document]
    queries: Mapping[str, Query]
    qrels: Qrels

    def __post_init__(self) -> None:
        if not self.corpus or not self.queries:
            raise DatasetError(f"{self.name}/{self.split}: corpus and queries must not be empty")
        if self.queries.keys() != self.qrels.keys():
            example = sorted(self.queries.keys() ^ self.qrels.keys())[0]
            raise DatasetError(f"{self.name}/{self.split}: queries and qrels differ, e.g. query {example!r}")
        for query_id, judged in self.qrels.items():
            for doc_id in judged:
                if doc_id not in self.corpus:
                    raise DatasetError(f"{self.name}/{self.split}: query {query_id!r} judges unknown document {doc_id!r}")
            if not any(grade > 0 for grade in judged.values()):
                raise DatasetError(f"{self.name}/{self.split}: query {query_id!r} has no relevant document")


def clean_text(text: str) -> str:
    """Light cleanup that keeps meaning: entities, invisible characters, controls, whitespace.

    Uses NFC, not NFKC: NFKC would turn "10⁵" into "105". Case, punctuation, and
    stemming are left to each retriever's tokenizer.
    """
    text = _ENTITY.sub(lambda match: html.unescape(match.group()), text)
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub(" ", text)
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def load_scifact(split: Split, root: str | Path | None = None) -> RetrievalDataset:
    """Load SciFact with the queries judged in ``split``.

    ``split`` has no default on purpose: tune on "train", report on "test".
    """
    return load_beir(Path(root) if root else _SCIFACT_DIR, name="scifact", split=split, url=SCIFACT_URL)


def load_beir(root: Path, *, name: str, split: str, url: str | None = None) -> RetrievalDataset:
    """Load a dataset in BEIR's layout: ``corpus.jsonl``, ``queries.jsonl``, ``qrels/<split>.tsv``."""
    paths = root / "corpus.jsonl", root / "queries.jsonl", root / "qrels" / f"{split}.tsv"
    for path in paths:
        if not path.is_file():
            hint = f" Download {url} and extract it to {root}." if url else ""
            raise DatasetError(f"Missing dataset file {path}.{hint}")
    corpus_path, queries_path, qrels_path = paths

    corpus: dict[str, Document] = {}
    for where, row in _read_jsonl(corpus_path):
        doc_id, text = _id_and_text(row, where, corpus)
        title, metadata = row.get("title", ""), row.get("metadata", {})
        if not isinstance(title, str) or not isinstance(metadata, dict):
            raise DatasetError(f"{where}: 'title' must be a string and 'metadata' an object")
        corpus[doc_id] = Document(doc_id, clean_text(title), text, {**metadata, "source": name})

    # Query metadata is dropped: in SciFact it lists the gold document ids, which would leak the answers.
    queries: dict[str, Query] = {}
    for where, row in _read_jsonl(queries_path):
        query_id, text = _id_and_text(row, where, queries)
        queries[query_id] = Query(query_id, text)

    qrels = _read_qrels(qrels_path, corpus, queries)
    return RetrievalDataset(name, split, corpus, {query_id: queries[query_id] for query_id in qrels}, qrels)


def _read_jsonl(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{where}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise DatasetError(f"{where}: expected a JSON object")
            yield where, row


def _id_and_text(row: dict[str, Any], where: str, seen: Mapping[str, object]) -> tuple[str, str]:
    row_id, text = row.get("_id"), row.get("text")
    if not isinstance(row_id, str) or not row_id:
        raise DatasetError(f"{where}: '_id' must be a non-empty string")
    if row_id in seen:
        raise DatasetError(f"{where}: duplicate id {row_id!r}")
    if not isinstance(text, str) or not (cleaned := clean_text(text)):
        raise DatasetError(f"{where}: 'text' must be a non-empty string")
    return row_id, cleaned


def _read_qrels(path: Path, corpus: Mapping[str, Document], queries: Mapping[str, Query]) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as file:
        if file.readline().rstrip("\r\n").split("\t") != _QRELS_HEADER:
            raise DatasetError(f"{path}:1: expected the header {_QRELS_HEADER}")
        for number, line in enumerate(file, start=2):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                query_id, doc_id, raw_grade = line.rstrip("\r\n").split("\t")
                grade = int(raw_grade)
            except ValueError as exc:
                raise DatasetError(f"{where}: expected query id, document id, and an integer score") from exc
            if grade < 0:
                raise DatasetError(f"{where}: score must not be negative")
            if query_id not in queries:
                raise DatasetError(f"{where}: unknown query {query_id!r}")
            if doc_id not in corpus:
                raise DatasetError(f"{where}: unknown document {doc_id!r}")
            judged = qrels.setdefault(query_id, {})
            if doc_id in judged:
                raise DatasetError(f"{where}: duplicate judgment for query {query_id!r}, document {doc_id!r}")
            judged[doc_id] = grade
    return qrels
