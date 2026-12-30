"""No network, credentials, embeddings or LLM required."""

import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from experiments import run
from experiments.dataset import DATASET, REVISION, cases
from experiments.metrics import (
    Audit, Rating, Usage, cited_claims, decision_metrics, retrieval_metrics, semantic_metrics, summarize,
)
from experiments.publish import publish
from experiments.run import measure
from src import __version__
from src.chunking import pack_paragraphs
from src.graph import build_graph
from src.ingestion import FdaOncologySource
from src.retriever import DocumentSearch, SearchIndex, to_evidence
from src.schemas import Evidence, FinalResponse, Source

ARCHIVE = run.RESULTS / "v0.1.0"


def archived_rows(folder):
    data = (folder / "rows.jsonl").read_bytes()
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["archive_version"] == ARCHIVE.name
    assert metadata["revision"] == REVISION
    assert metadata["dataset_sha256"] == hashlib.sha256(DATASET.read_bytes()).hexdigest()
    assert metadata["run_id"] == hashlib.sha256(data).hexdigest()
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == metadata["requested"]
    assert summarize(rows) == json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return rows


def test_release_archive_matches_the_english_benchmark():
    expected = {case["id"]: case for case in cases()}
    folders = {ARCHIVE / "retrieval" / strategy / mode
               for strategy in ("recursive", "paragraphs") for mode in ("dense", "bm25", "hybrid", "rerank")}
    smoke = ARCHIVE / "end_to_end" / "bm25-decompose"
    assert {p.parent for p in ARCHIVE.rglob("metadata.json")} == folders | {smoke}
    for folder in folders | {smoke}:
        rows = archived_rows(folder)
        ids = ["m01", "u04", "u05"] if folder == smoke else list(expected)
        assert [row["id"] for row in rows] == ids
        for row in rows:
            case = expected[row["id"]]
            assert row["question"] == case["question"] and row["category"] == case["category"]
            assert row["scores"]["error_rate"] == 0
            if folder == smoke:
                response = FinalResponse.model_validate(row["response"])
                assert decision_metrics(case, response)["abstention_accuracy"] == 1
            else:
                assert row["queries"] == [case["question"]]
                assert row["scores"]["llm_calls"] == 0


@pytest.mark.skipif(os.getenv("RUN_FDA_RETRIEVAL") != "1", reason="requires tokenizer and FDA snapshot")
def test_release_recall_matches_indexed_passages(monkeypatch):
    monkeypatch.delenv("FDA_ONCOLOGY_PATH", raising=False)
    gold = {case["id"]: case["evidence"] for case in cases()}
    for strategy in ("recursive", "paragraphs"):
        index = SearchIndex(FdaOncologySource(), strategy)
        passages = {doc.metadata["chunk_id"]: to_evidence(doc) for doc in index.chunks}
        lexical = DocumentSearch(index, "bm25", k=4)
        for mode in ("bm25", "dense", "hybrid", "rerank"):
            for row in archived_rows(ARCHIVE / "retrieval" / strategy / mode):
                ids, = row["retrieved"]
                assert len(ids) == len(set(ids)) <= 4
                hits = [passages[chunk_id] for chunk_id in ids]
                assert retrieval_metrics(gold[row["id"]], hits).items() <= row["scores"].items()
                if mode == "bm25":
                    assert lexical(row["question"]) == hits


def test_benchmark_unique_questions_and_labels():
    rows = cases()
    assert len(rows) == len({r["question"] for r in rows}) == 50
    assert sum(row["abstain"] for row in rows) == 10
    assert sum(len(row["evidence"]) > 1 for row in rows) == 12
    assert all(row["abstain"] != bool(row["evidence"]) for row in rows)


def test_repeated_runs_preserve_version_and_have_distinct_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    args = SimpleNamespace(strategy="recursive", full=False, judge=False, trace=False)
    search = Mock(mode="bm25", return_value=[])
    search.index.chunks = []
    for _ in range(2):
        assert run.run_variant(search, cases()[:1], args, (0, 0)) == 0
    paths = list(tmp_path.iterdir())
    assert len(paths) == 2
    for path in paths:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["project_version"] == f"v{__version__}"
        assert UUID(metadata["run_id"]).version == 4
        assert path.name == f"v{__version__}-recursive-bm25-{metadata['run_id']}"


def test_paragraph_packing_no_overlap_and_long_paragraph_fallback():
    segments = pack_paragraphs("a\nbb\ncc\n123456789", len, 5, lambda s: [s[:5], s[5:]])
    assert segments == ["a\nbb", "cc", "12345", "6789"]


def test_span_recall_penalizes_right_document_wrong_chunk_and_ignores_fifth_hit():
    def hit(doc_id, text):
        return Evidence(doc_id=doc_id, text=text, source="demo", chunk_id=doc_id + ":x")

    hits = [hit("a", "gold a"), hit("a", "gold a"), hit("b", "wrong"), hit("c", "gold b"), hit("b", "gold b")]
    assert retrieval_metrics({"a": "gold a", "b": "gold b"}, hits) == {
        "recall_at_4": 0.5, "document_recall_at_4": 1.0, "all_evidence_at_4": 0.0,
    }
    assert retrieval_metrics({}, hits) == {}


def test_semantic_metrics_use_distinct_denominators():
    sources = [Source(doc_id="a", source="article", chunk_id=str(i), quote="text") for i in (1, 2)]
    response = FinalResponse(status="answered", sources=sources, answer="One. [1][2] Two. [2]")
    claims = cited_claims(response)
    assert claims == [{"text": "One.", "citations": [1, 2]}, {"text": "Two.", "citations": [2]}]
    audit = Audit(answers_reference=False, ratings=[
        Rating(claim_number=1, entailed_by_context=True, relevant_citations=[1], fully_supported_by_citations=True),
        Rating(claim_number=2, entailed_by_context=True, relevant_citations=[], fully_supported_by_citations=False),
    ])
    assert semantic_metrics(claims, audit) == {
        "citation_precision": 1 / 3, "faithfulness": 1, "citation_coverage": 0.5, "answers_reference": 0,
    }
    audit.ratings[1].relevant_citations = [3]
    with pytest.raises(ValueError):
        semantic_metrics(claims, audit)


def test_error_and_false_abstention_never_score_as_correct():
    for case in (cases()[0], cases()[-1]):
        error = FinalResponse(status="error", answer="Provider error", language="en")
        assert decision_metrics(case, error)["abstention_accuracy"] == 0
    case = cases()[0]
    refusal = FinalResponse(status="insufficient_evidence", answer="No evidence.")
    assert decision_metrics(case, refusal)["abstention_accuracy"] == 0


def test_usage_distinguishes_missing_metadata_and_free_pricing():
    usage = Usage()
    usage.on_chat_model_start({}, [])
    assert "estimated_usd" not in usage.scores(0, 0)
    answer = AIMessage(content="ok", usage_metadata={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30})
    usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=answer)]]))
    assert usage.scores(1, 3)["estimated_usd"] == pytest.approx(0.00007)
    assert usage.scores(0, 0)["estimated_usd"] == 0


def test_measure_collects_first_and_last_retrieval_and_queries():
    case = cases()[0]
    parent, span = next(iter(case["evidence"].items()))
    doc = Evidence(doc_id=parent, chunk_id="chunk", text=span, source="test")
    search = Mock(side_effect=[[], [doc]])
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = [
        {"query": "Study B-005"},
        {"decision": "adequate", "useful_ids": [1], "feedback": ""},
        {"claims": [{"text": "105 patients participated.", "references": [{"evidence_id": 1, "quote": span}]}]},
        {"checks": [{"claim_number": 1, "supported": True, "correctly_attributed": True}],
         "complete": True, "missing_evidence": False, "conflict_or_policy_violation": False, "feedback": ""},
    ]
    row = measure(case, search, build_graph(search, model, routing="direct"))
    assert row["scores"]["recall_at_4"] == 0
    assert row["scores"]["last_recall_at_4"] == 1
    assert row["plan_kind"] == "direct" and row["scores"]["abstention_accuracy"] == 1
    assert row["queries"] == [case["question"], "Study B-005"]
    assert "faithfulness" not in row["scores"]
    other = measure(cases()[-1], lambda _: [], None)
    assert summarize([row, other])["all"]["recall_at_4"]["n"] == 1


def test_langsmith_replay_uses_saved_outputs_and_no_model(tmp_path, monkeypatch):
    case = cases()[0]
    metadata = {"revision": REVISION, "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
                "strategy": "paragraphs", "retrieval": "bm25", "routing": None}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    row = measure(case, lambda _: [], None)
    (tmp_path / "rows.jsonl").write_text(json.dumps(row))
    client = Mock()
    client.has_dataset.return_value = False
    client.list_examples.return_value = [SimpleNamespace(inputs=case, outputs=case)]
    evaluate = Mock()
    monkeypatch.setattr("experiments.publish.evaluate", evaluate)
    publish(tmp_path, client)
    assert len(client.create_examples.call_args.kwargs["examples"]) == 50
    replay = evaluate.call_args.args[0]
    scorer, = evaluate.call_args.kwargs["evaluators"]
    assert replay(case) == row
    feedback = scorer(row)
    assert {"key": "recall_at_4", "score": 0} in feedback["results"]
