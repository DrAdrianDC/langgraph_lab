"""Tests for the swappable ingestion adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion import FdaOncologySource, JsonlSource
from src.ingestion.registry import available_sources, get_source, load_documents


def test_default_registry_includes_web_and_jsonl() -> None:
    assert available_sources() == ["fda_oncology", "jsonl", "web"]
    assert isinstance(get_source("fda_oncology"), FdaOncologySource)
    assert get_source("web").name == "web"
    assert get_source("jsonl").name == "jsonl"


def test_unknown_ingestion_source_raises() -> None:
    with pytest.raises(ValueError, match="Unknown ingestion source"):
        get_source("pdf")


def test_jsonl_source_loads_documents_without_touching_the_graph(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "content": "First knowledge record.",
                        "title": "Doc A",
                        "source": "demo",
                    }
                ),
                json.dumps(
                    {
                        "text": "Second knowledge record.",
                        "title": "Doc B",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    documents = JsonlSource(corpus).load()

    assert len(documents) == 2
    assert documents[0].page_content == "First knowledge record."
    assert documents[0].metadata["title"] == "Doc A"
    assert documents[1].page_content == "Second knowledge record."
    assert documents[1].metadata["source"] == corpus.name
    assert documents[1].metadata["doc_id"] != documents[0].metadata["doc_id"]


def test_load_documents_uses_registered_jsonl_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"content": "Template record."}) + "\n", encoding="utf-8")
    monkeypatch.setattr("src.ingestion.jsonl.INGESTION_PATH", str(corpus))

    documents = load_documents("jsonl")
    assert documents[0].page_content == "Template record."


FDA = {
    "content": "UPDATE: withdrawal for indication A.", "source": "fda_oncology",
    "url": "https://www.fda.gov/drugs/notice", "date": "4/13/2021",
    "version": "2.1", "status": "withdrawn", "title": "Approval for indication A",
    "rag_id": "record-a",
}


def test_fda_preserves_source_and_withdrawal(tmp_path, monkeypatch):
    path = tmp_path / "local.jsonl"
    path.write_text(json.dumps(FDA), encoding="utf-8")
    monkeypatch.setenv("FDA_ONCOLOGY_PATH", str(path))
    doc, = load_documents("fda_oncology")
    assert doc.metadata["date"] == "2021-04-13"
    assert doc.metadata["doc_id"] == FDA["rag_id"]
    assert doc.metadata["url"] == FDA["url"]
    assert "WITHDRAWN" in doc.metadata["warning"]


@pytest.mark.parametrize("change", [
    {"status": ""}, {"status": "unknown"}, {"url": "https://fake.fda.gov.example/a"},
    {"date": "unknown"}, {"rag_id": None}, {"content": " "}, {"version": "1.0"},
])
def test_fda_rejects_invalid_rows(tmp_path, change):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(FDA | change), encoding="utf-8")
    with pytest.raises(ValueError):
        FdaOncologySource(path).load()


def test_fda_rejects_duplicate_records(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    path.write_text((json.dumps(FDA) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        FdaOncologySource(path).load()


def test_cached_snapshot_is_checked(tmp_path, monkeypatch):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(FDA), encoding="utf-8")
    monkeypatch.delenv("FDA_ONCOLOGY_PATH", raising=False)
    monkeypatch.setattr("src.ingestion.fda_oncology.CACHE", path)
    with pytest.raises(ValueError, match="pinned snapshot"):
        FdaOncologySource().load()
