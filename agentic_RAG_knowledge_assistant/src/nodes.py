"""Single-turn evidence workflow. Only finalization can publish factual claims."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TypeVar, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel

from src import prompts
from src.answers import attribution_error, render_answer
from src.config import MAX_REPAIRS, MAX_RETRIES, get_chat_model, invoke_structured
from src.retriever import Search
from src.routing import ROUTING_MODES, plan, search_tool, social_reply
from src.schemas import Draft, Evidence, FinalResponse, Grade, ModelOutput, Rewrite, Verification

T = TypeVar("T", bound=ModelOutput)


class Question(TypedDict):
    question: str


class Result(TypedDict):
    final: FinalResponse


class RAGState(Question, total=False):
    plan_kind: str
    queries: list[str]
    executed_queries: list[str]
    rounds: int
    searches: list[str]
    repairs: int
    evidence: dict[int, Evidence]
    selected: dict[int, Evidence]
    draft: Draft | None
    feedback: str
    outcome: str
    scope_message: str
    final: FinalResponse


def _passages(evidence: dict[int, Evidence]) -> list[dict]:
    return [
        {"id": i, **doc.model_dump(include={"title", "date", "status", "text"})}
        for i, doc in evidence.items()
    ]


class Nodes:
    def __init__(
        self, search: Search, model: BaseChatModel | None, policy: str, notice: str,
        scope_error: Callable[[str], str] | None, routing: str, k: int,
    ):
        if routing not in ROUTING_MODES or k < 1:
            raise ValueError(f"Expected routing in {ROUTING_MODES} and a positive k.")
        self.retrieval = search_tool(search, routing, k)
        self.routing = routing
        self.model = model
        self.policy = policy
        self.notice = notice
        self.scope_error = scope_error

    def _ask(self, schema: type[T], instruction: str, **payload) -> T:
        system = "\n".join((prompts.SYSTEM, self.policy, instruction))
        messages = [("system", system), ("human", json.dumps(payload, ensure_ascii=False))]
        result = invoke_structured(self.model if self.model is not None else get_chat_model(), schema, messages)
        return schema.model_validate(result)

    def route_request(self, state: RAGState) -> dict:
        question = state["question"].strip()
        if not question:
            raise ValueError("Empty question.")
        social = social_reply(question)
        if social:
            return {"outcome": "direct", "plan_kind": "local",
                    "final": FinalResponse(status="direct", answer=social)}
        message = self.scope_error(question) if self.scope_error else ""
        if message:
            return {"scope_message": message, "outcome": "out_of_scope", "plan_kind": "policy"}
        if self.routing == "direct":
            return {"outcome": "search", "queries": [question], "plan_kind": "direct"}
        return {"outcome": "plan"}

    def plan_search(self, state: RAGState) -> dict:
        kind, queries = plan(
            self.model if self.model is not None else get_chat_model(),
            self.retrieval, state["question"].strip(), self.routing,
        )
        if not queries:
            return {"outcome": "direct", "plan_kind": kind, "final": FinalResponse(
                status="direct", answer="I can search the documents and answer questions with citations.",
            )}
        return {"outcome": "search", "plan_kind": kind, "queries": queries}

    def retrieve(self, state: RAGState) -> dict:
        queries = state["queries"]
        args = {"query": queries[0]}
        if len(queries) == 2:
            args["second_query"] = queries[1]
        # Pass validated arguments instead of a ToolCall to preserve typed Evidence.
        hits = self.retrieval.invoke(args)
        return {
            "executed_queries": queries,
            "rounds": state.get("rounds", 0) + 1,
            "searches": [*state.get("searches", []), *queries],
            "evidence": dict(enumerate(hits, 1)),
            "selected": {}, "draft": None, "feedback": "", "outcome": "",
        }

    def grade_evidence(self, state: RAGState) -> dict:
        evidence = state["evidence"]
        if not evidence:
            return {"outcome": "insufficient", "feedback": "No passages found."}
        grade = self._ask(
            Grade, prompts.GRADE_PROMPT, question=state["question"], evidence=_passages(evidence),
        )
        if grade.decision != "adequate":
            return {"outcome": grade.decision, "feedback": grade.feedback}
        if not grade.useful_ids or not set(grade.useful_ids).issubset(evidence):
            return {"outcome": "insufficient", "feedback": "No valid selection."}
        return {"outcome": "adequate", "selected": {i: evidence[i] for i in grade.useful_ids}}

    def rewrite_query(self, state: RAGState) -> dict:
        rewrite = self._ask(
            Rewrite, prompts.REWRITE_PROMPT, question=state["question"],
            previous=state["searches"], missing=state["feedback"],
        )
        query = " ".join(rewrite.query.split())
        if not query or len(query) > 512 or query.casefold() in {
            " ".join(q.split()).casefold() for q in state["searches"]
        }:
            return {"outcome": "reject"}
        return {"queries": [query], "outcome": "retry"}

    def draft_answer(self, state: RAGState) -> dict:
        draft = self._ask(
            Draft, prompts.GENERATE_PROMPT, question=state["question"],
            evidence=_passages(state["selected"]), feedback=state["feedback"],
        )
        return {"draft": draft}

    def verify_answer(self, state: RAGState) -> dict:
        draft = state["draft"]
        if not draft or not draft.claims:
            return {"outcome": "insufficient", "feedback": "No supported answer drafted."}
        error = attribution_error(draft, state["selected"])
        if not error:
            verdict = self._ask(
                Verification, prompts.VERIFY_PROMPT, question=state["question"],
                evidence=_passages(state["evidence"]), draft=draft.model_dump(),
            )
            if verdict.conflict_or_policy_violation:
                return {"outcome": "reject"}
            if verdict.missing_evidence:
                return {"outcome": "insufficient", "feedback": verdict.feedback}
            if (
                verdict.complete and len(verdict.checks) == len(draft.claims)
                and all(check.claim_number == i and check.supported and check.correctly_attributed
                        for i, check in enumerate(verdict.checks, 1))
            ):
                return {"outcome": "verified"}
            error = verdict.feedback or "Incomplete or unsupported claim. Recheck every citation."
        repairs = state.get("repairs", 0)
        if repairs >= MAX_REPAIRS:
            return {"outcome": "reject"}
        return {"outcome": "repair", "feedback": error, "repairs": repairs + 1}

    def finalize_response(self, state: RAGState) -> Result:
        if state["outcome"] != "verified" or not state["draft"]:
            raise ValueError("No verified draft.")
        return {"final": render_answer(state["draft"], state["selected"], self.notice)}

    def abstain(self, state: RAGState) -> Result:
        outside = state["outcome"] == "out_of_scope"
        message = state.get("scope_message") or "This question falls outside the scope of these documents."
        return {"final": FinalResponse(
            status="out_of_scope" if outside else "insufficient_evidence",
            answer=message if outside else (
                "I could not find enough evidence in these documents to verify an answer."
            ),
            notice=self.notice,
        )}


def route(state: RAGState) -> str:
    if state["outcome"] == "insufficient":
        return "rewrite_query" if state["rounds"] <= MAX_RETRIES else "abstain"
    return {
        "adequate": "draft_answer", "repair": "draft_answer",
        "verified": "finalize_response", "retry": "retrieve",
    }.get(state["outcome"], "abstain")
