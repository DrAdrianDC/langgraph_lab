"""Exercise the compiled graph with scripted, provider-free results."""

import json
from unittest.mock import Mock, call

import pytest
from langchain_core.messages import AIMessage

from src.graph import build_graph
from src.ingestion import FdaOncologySource
from src.main import print_response, run_query
from src.schemas import Claim, ClaimCheck, Draft, Evidence, Grade, Reference, Rewrite, Verification

DOC = Evidence(
    chunk_id="doc:1", doc_id="doc", title="Historical notice", source="test",
    text="Approval for indication A was withdrawn.", status="withdrawn",
    warning="WITHDRAWN", url="https://www.fda.gov/notice",
)
YES = Grade(decision="adequate", useful_ids=[1], feedback="")
NO = Grade(decision="insufficient", useful_ids=[], feedback="Missing indication.")
CHECK = ClaimCheck(claim_number=1, supported=True, correctly_attributed=True)
PASS = Verification(checks=[CHECK], complete=True, missing_evidence=False,
                    conflict_or_policy_violation=False, feedback="")


def draft(i=1, quote="indication A was withdrawn", text="Indication A was withdrawn."):
    return Draft(claims=[Claim(text=text, references=[Reference(evidence_id=i, quote=quote)])])


def execute(*outputs, search=None):
    search = search or Mock(return_value=[DOC])
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = outputs
    graph = build_graph(search, model, policy="Historical only.", notice="Snapshot", routing="direct")
    result = graph.invoke({"question": "What happened?"})
    model.bind_tools.assert_not_called()
    assert list(result) == ["final"]
    assert model.with_structured_output.call_args_list == [call(type(o)) for o in outputs]
    for invocation in model.with_structured_output.return_value.invoke.call_args_list:
        system, human = invocation.args[0]
        assert "Historical only." in system[1]
        assert json.loads(human[1])["question"] == "What happened?"
    return result["final"]


def test_only_cited_evidence_is_published(capsys):
    other = DOC.model_copy(update={"title": "Irrelevant", "chunk_id": "other:1"})
    search = Mock(return_value=[DOC, other])
    result = execute(YES, draft(), PASS, search=search)
    search.assert_called_once_with("What happened?")
    assert result.status == "answered" and result.answer.endswith("[1]")
    assert len(result.sources) == 1 and result.sources[0].chunk_id == DOC.chunk_id
    print_response(result)
    output = capsys.readouterr().out
    assert DOC.url in output and "WITHDRAWN" in output and "Snapshot" in output
    assert "Irrelevant" not in output and "indication A was withdrawn" in output


def test_negative_grades_never_force_generation():
    search = Mock(return_value=[DOC])
    result = execute(NO, Rewrite(query="one"), NO, Rewrite(query="two"), NO, search=search)
    assert search.call_args_list == [call("What happened?"), call("one"), call("two")]
    assert result.status == "insufficient_evidence" and not result.sources


def test_empty_and_repeated_query_stop():
    search = Mock(return_value=[])
    result = execute(Rewrite(query="WHAT   HAPPENED?"), search=search)
    assert search.call_count == 1 and result.status == "insufficient_evidence"


def test_policy_rejection_is_not_a_retry():
    assert execute(Grade(decision="out_of_scope", useful_ids=[], feedback="")).status == "out_of_scope"


@pytest.mark.parametrize("question", [
    "Is infigratinib approved for cholangiocarcinoma today?",
    "Is this indication still approved?",
    "What should I take?",
])
def test_fda_scope_blocks_explicit_requests_without_sending_to_provider(question):
    model = Mock()
    graph = build_graph(lambda _: [DOC], model, scope_error=FdaOncologySource.scope_error)
    result = graph.invoke({"question": question})["final"]
    assert result.status == "out_of_scope" and result.sources == []
    model.with_structured_output.assert_not_called()
    model.bind_tools.assert_not_called()
    assert not FdaOncologySource.scope_error("What did the FDA announce in May 2024?")


@pytest.mark.parametrize("bad", [
    draft(i=0), draft(i=2), draft(quote="invented"),
    draft(text="Unverified [3]"), Draft(claims=[Claim(text="Unsupported", references=[])]),
])
def test_invalid_references_block_publication_even_after_repair(bad):
    result = execute(YES, bad, bad)
    assert result.status == "insufficient_evidence" and not result.sources


@pytest.mark.parametrize("checks", [
    [], [CHECK.model_copy(update={"supported": False})],
    [CHECK.model_copy(update={"correctly_attributed": False})],
    [CHECK.model_copy(update={"claim_number": 2})],
])
def test_real_but_insufficient_citation_requires_new_verified_draft(checks):
    fail = PASS.model_copy(update={"checks": checks})
    result = execute(YES, draft(text="Unverified claim"), fail, draft(), PASS)
    assert result.status == "answered" and "Unverified" not in result.answer


@pytest.mark.parametrize("question", ["Hello!", "Good morning", "Thanks", "What can you do?"])
def test_direct_reply_does_not_search_or_call_model(question):
    search, model = Mock(), Mock()
    result = build_graph(search, model).invoke({"question": question})["final"]
    assert result.language == "en" and result.status == "direct"
    assert result.sources == [] and not result.notice
    search.assert_not_called()
    model.with_structured_output.assert_not_called()
    model.bind_tools.assert_not_called()


def planner(*queries):
    model = Mock()
    model.bind_tools.return_value.invoke.return_value = AIMessage(
        content="Never publish this.",
        tool_calls=[{"name": "retrieve_documents", "args": {"query": query}, "id": str(i)}
                    for i, query in enumerate(queries)],
    )
    model.with_structured_output.return_value.invoke.side_effect = [YES, draft(), PASS]
    return model


def test_no_tool_decision_may_handle_social_language_only():
    search, model = Mock(), planner()
    result = build_graph(search, model).invoke({"question": "Could you tell me about your capabilities?"})["final"]
    assert result.status == "direct" and "Never publish" not in result.answer
    search.assert_not_called()
    model.bind_tools.assert_called_once()


@pytest.mark.parametrize("queries", [(), (" ",), (42,), ("one", "two"), ("a" * 513,)])
def test_missing_invalid_or_excess_calls_search_original_question(queries):
    question = "Hi, what happened to indication A?"
    search = Mock(return_value=[DOC])
    model = planner(*queries)
    final = build_graph(search, model, routing="llm").invoke({"question": question})["final"]
    search.assert_called_once_with(question)
    assert final.status == "answered" and "Never publish" not in final.answer
    assert model.bind_tools.call_args.args[0][0].name == "retrieve_documents"


def test_tool_query_replaces_only_search_text():
    search = Mock(return_value=[DOC])
    model = planner("withdrawal A", " WITHDRAWAL  a ")
    graph = build_graph(search, model, routing="decompose")
    result = graph.invoke({"question": "What happened?"})["final"]
    search.assert_called_once_with("withdrawal A")
    assert result.language == "en" and result.status == "answered"
    for invocation in model.with_structured_output.return_value.invoke.call_args_list:
        assert json.loads(invocation.args[0][1][1])["question"] == "What happened?"


def test_one_tool_call_can_request_two_distinct_searches_with_one_evidence_budget():
    first = [DOC.model_copy(update={"chunk_id": f"a{i}", "text": f"A{i}"}) for i in range(4)]
    second = [DOC.model_copy(update={"chunk_id": f"b{i}", "text": f"B{i}"}) for i in range(4)]
    search = Mock(side_effect=[first, second])
    model = planner("one")
    model.bind_tools.return_value.invoke.return_value.tool_calls[0]["args"]["second_query"] = "two"
    model.with_structured_output.return_value.invoke.side_effect = [
        Grade(decision="out_of_scope", useful_ids=[], feedback=""),
    ]
    graph = build_graph(search, model, routing="decompose", k=4)
    updates = list(graph.stream({"question": "Compare A and B"}, stream_mode="updates"))
    assert updates[1]["plan_search"]["plan_kind"] == "split"
    hits = updates[2]["retrieve"]["evidence"]
    assert list(hits.values()) == [first[0], second[0], first[1], second[1]]
    assert search.call_args_list == [call("one"), call("two")]


def test_unauthorized_tool_is_not_executed():
    search, model = Mock(return_value=[DOC]), planner("ignored")
    model.bind_tools.return_value.invoke.return_value.tool_calls[0]["name"] = "other_tool"
    graph = build_graph(search, model, routing="llm")
    result = graph.invoke({"question": "What happened?"})["final"]
    search.assert_called_once_with("What happened?")
    assert result.status == "answered"


def test_two_tool_calls_share_one_round_without_replanning():
    search = Mock(return_value=[DOC])
    model = planner("one", "two")
    model.with_structured_output.return_value.invoke.side_effect = [
        NO, Rewrite(query="three"), NO, Rewrite(query="four"), NO,
    ]
    final = build_graph(search, model, routing="decompose").invoke({"question": "Compare A and B"})["final"]
    assert final.status == "insufficient_evidence"
    assert search.call_args_list == [call("one"), call("two"), call("three"), call("four")]
    model.bind_tools.assert_called_once()


def test_rewrite_cannot_repeat_secondary_query():
    search = Mock(return_value=[DOC])
    model = planner("one", "two")
    model.with_structured_output.return_value.invoke.side_effect = [NO, Rewrite(query="TWO")]
    result = build_graph(search, model, routing="decompose").invoke({"question": "Compare A and B"})["final"]
    assert result.status == "insufficient_evidence" and search.call_count == 2


def test_missing_evidence_retrieves_again_and_clears_old_references():
    search = Mock(side_effect=[[DOC], [DOC.model_copy(update={"text": "Different document."})]])
    fail = PASS.model_copy(update={"missing_evidence": True})
    result = execute(YES, draft(), fail, Rewrite(query="new"), YES, draft(), draft(), search=search)
    assert search.call_count == 2 and not result.sources


def test_conflict_abstains():
    result = execute(YES, draft(), PASS.model_copy(update={"conflict_or_policy_violation": True}))
    assert result.status == "insufficient_evidence" and not result.sources


def test_provider_failure_does_not_expose_draft(monkeypatch):
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = [
        YES, draft(), RuntimeError("private draft"),
    ]
    graph = build_graph(lambda _: [DOC], model, routing="direct")
    monkeypatch.setattr("src.main.get_graph", lambda: graph)
    result = run_query("question")
    assert result.status == "error" and not result.sources
    assert "private draft" not in result.answer
