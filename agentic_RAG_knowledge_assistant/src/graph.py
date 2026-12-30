"""Assemble and compile the agentic RAG StateGraph."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.config import MAX_REPAIRS, MAX_RETRIES, RETRIEVER_K, ROUTING_MODE, retrieval_mode_for
from src.ingestion import get_source
from src.nodes import Nodes, Question, RAGState, Result, route
from src.retriever import DocumentSearch, Search, SearchIndex


def build_graph(
    search: Search, model: BaseChatModel | None = None, *, policy: str = "", notice: str = "",
    routing: str = ROUTING_MODE, k: int = RETRIEVER_K,
    scope_error: Callable[[str], str] | None = None,
) -> CompiledStateGraph:
    nodes = Nodes(search, model, policy, notice, scope_error, routing, k)
    workflow = StateGraph(RAGState, input_schema=Question, output_schema=Result)
    workflow.add_node(nodes.route_request)
    workflow.add_node(nodes.plan_search)
    workflow.add_node(nodes.retrieve)
    workflow.add_node(nodes.grade_evidence)
    workflow.add_node(nodes.rewrite_query)
    workflow.add_node(nodes.draft_answer)
    workflow.add_node(nodes.verify_answer)
    workflow.add_node(nodes.finalize_response)
    workflow.add_node(nodes.abstain)

    workflow.add_edge(START, "route_request")
    workflow.add_conditional_edges(
        "route_request", lambda state: state["outcome"],
        {"direct": END, "search": "retrieve", "plan": "plan_search", "out_of_scope": "abstain"},
    )
    workflow.add_conditional_edges(
        "plan_search", lambda state: state["outcome"], {"direct": END, "search": "retrieve"},
    )
    workflow.add_edge("retrieve", "grade_evidence")
    workflow.add_conditional_edges("grade_evidence", route, ["draft_answer", "rewrite_query", "abstain"])
    workflow.add_conditional_edges("rewrite_query", route, ["retrieve", "abstain"])
    workflow.add_edge("draft_answer", "verify_answer")
    workflow.add_conditional_edges(
        "verify_answer", route, ["finalize_response", "rewrite_query", "draft_answer", "abstain"],
    )
    workflow.add_edge("finalize_response", END)
    workflow.add_edge("abstain", END)
    return workflow.compile().with_config(
        recursion_limit=8 + 5 * MAX_RETRIES + 2 * MAX_REPAIRS,
    )


def graph_for(search: DocumentSearch, *, routing: str = ROUTING_MODE) -> CompiledStateGraph:
    source = search.source
    return build_graph(
        search, routing=routing, k=search.k,
        policy=getattr(source, "policy", ""), notice=getattr(source, "notice", ""),
        scope_error=getattr(source, "scope_error", None),
    )


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """One configured graph and index per CLI process; new state per question."""
    source = get_source()
    return graph_for(DocumentSearch(SearchIndex(source), retrieval_mode_for(source.name)))
