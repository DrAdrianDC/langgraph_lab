"""Offline tests for the boundary between document metadata and public citations."""

import json
import os
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from src.answers import attribution_error, render_answer
from src.config import retrieval_mode_for
from src.ingestion import FdaOncologySource, JsonlSource, WebPagesSource
from src.ranking import BM25, fuse, interleave
from src.retriever import DenseSearch, DocumentSearch, SearchIndex, to_evidence
from src.schemas import Claim, Draft, FinalResponse, Reference


def test_fda_default_does_not_change_other_adapters_or_explicit_choices(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    assert retrieval_mode_for(FdaOncologySource.name) == "bm25"
    assert retrieval_mode_for(JsonlSource.name) == "dense"
    assert retrieval_mode_for(WebPagesSource.name) == "dense"
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    assert retrieval_mode_for(FdaOncologySource.name) == "hybrid"


def test_retriever_preserves_ids_and_limits_metadata(tmp_path):
    file = tmp_path / "demo.jsonl"
    record = {"text": "Evidence A.", "id": 0, "title": "First", "extra": "not for the model"}
    file.write_text(json.dumps(record), encoding="utf-8")
    search = DenseSearch(JsonlSource(file))
    doc, = search.source.load()
    doc.metadata["chunk_id"] = "0:1"
    search.index.store = Mock()
    search.index.store.similarity_search.return_value = [doc]
    evidence, = search("test")
    assert evidence.doc_id == "0" and evidence.chunk_id == "0:1"
    assert evidence.source == "demo.jsonl"
    assert "extra" not in evidence.model_dump()


def test_ranking_modes_keep_original_ids_and_share_candidates():
    index = SearchIndex(Mock())
    index.chunks = [
        Document(page_content=text, metadata={"source": "test", "doc_id": str(i), "chunk_id": f"{i}:1"})
        for i, text in enumerate(["Study B-005 with lurbinectedin", "Lurbinectedin", "Study X"])
    ]
    a, b, c = map(to_evidence, index.chunks)
    lexical = DocumentSearch(index, "bm25", k=2)
    lexical.prepare()
    assert "store" not in vars(index) and "cross_encoder" not in vars(index)
    assert lexical("B-005") == [a]
    assert lexical("missingterm") == []
    assert BM25([]).search("study", 4) == []
    assert interleave([[a, b], [c, b]], 2) == [a, c]
    assert interleave([[a, b], [a, c]], 4) == [a, b, c]
    assert fuse([[a, b], [c, b]], 1) == [b]
    index.store = Mock()
    index.store.similarity_search.return_value = list(reversed(index.chunks))
    assert DocumentSearch(index, "dense", k=3)("B-005") == [c, b, a]
    assert DocumentSearch(index, "hybrid", k=1)("B-005") == [a]
    index.cross_encoder = Mock()
    index.cross_encoder.predict.return_value = [0.1, 0.3, 0.9]
    assert DocumentSearch(index, "rerank", k=1)("B-005") == [b]
    assert len(index.cross_encoder.predict.call_args.args[0]) == 3


def test_web_url_and_title_are_available_for_citations(monkeypatch):
    page = Mock(text="<title>Public notice</title><article>Text</article>")
    monkeypatch.setattr("src.ingestion.web.requests.get", Mock(return_value=page))
    url = "https://example.org/notice"
    doc, = WebPagesSource([url]).load()
    assert doc.metadata == {"url": url, "title": "Public notice", "source": url, "doc_id": url}


def test_numbering_is_by_first_use_and_excludes_unused_chunks():
    docs = {
        i: to_evidence(Document(page_content=f"Text {i}.", metadata={
            "source": "test", "doc_id": str(i), "chunk_id": f"{i}:1",
        })) for i in [1, 2, 3]
    }
    ref = Reference(evidence_id=3, quote="Text 3.")
    other = Reference(evidence_id=1, quote="Text 1.")
    draft = Draft(claims=[Claim(text="A.", references=[ref, other]), Claim(text="B.", references=[ref])])
    assert not attribution_error(draft, docs)
    result = render_answer(draft, docs, "")
    assert result.answer == "A. [1][2] B. [1]"
    assert [s.doc_id for s in result.sources] == ["3", "1"]
    with pytest.raises(ValidationError):
        FinalResponse(status="answered", answer="Missing [3]", sources=result.sources)


@pytest.mark.skipif(os.getenv("RUN_FDA_RETRIEVAL") != "1", reason="requires MiniLM and FDA snapshot")
def test_published_snapshot_and_real_dense_retrieval(monkeypatch):
    monkeypatch.delenv("FDA_ONCOLOGY_PATH", raising=False)
    source = FdaOncologySource()
    docs = source.load()
    assert len(docs) == 318
    assert sum(d.metadata["status"] == "withdrawn" for d in docs) == 4
    search = DenseSearch(source)
    for drug in ("infigratinib", "melphalan flufenamide"):
        hits = search(f"FDA withdrawal of approval of {drug}")
        assert any(
            drug in doc.title.lower() and doc.status == "withdrawn"
            and doc.text.startswith("UPDATE:") and doc.chunk_id.startswith(doc.doc_id + ":")
            for doc in hits
        )
