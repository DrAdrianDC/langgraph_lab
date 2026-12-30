"""Bounded tool routing. Never publish the planner's free-form response."""

import re

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.ranking import interleave
from src.retriever import Search
from src.schemas import Evidence

ROUTING_MODES = ("direct", "llm", "decompose")

_SOCIAL = {
    "Hello! What would you like to look up?": {
        "hi", "hey", "hello", "hello there", "hi there", "good morning", "good afternoon",
        "good evening", "how are you", "hi how are you", "hello how are you",
    },
    "You're welcome!": {"thanks", "thank you", "thanks a lot", "thank you very much", "thanks for your help"},
    "Goodbye!": {"bye", "goodbye", "see you"},
    "I can search the documents and answer with citations. Ask a specific question.": {
        "help", "what can you do", "how do you work", "how can you help me",
    },
}


def social_reply(text: str) -> str:
    normalized = " ".join(re.findall(r"\w+", text.casefold()))
    return next((reply for reply, phrases in _SOCIAL.items() if normalized in phrases), "")


def _safe_small_talk(text: str) -> bool:
    # A no-tool decision is only admissible for conversational language.
    words = re.findall(r"\w+", text.casefold())
    allowed = {
        "hello", "hi", "hey", "there", "good", "morning", "afternoon", "evening", "day",
        "thank", "thanks", "you", "so", "very", "much", "again", "for", "the", "help",
        "please", "can", "could", "me", "how", "are", "doing", "what", "do", "your",
        "capabilities", "assistant", "tell", "about", "yourself", "bye", "goodbye",
    }
    return bool(words) and set(words) <= allowed


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    query: str = Field(min_length=1)


class Comparison(Query):
    second_query: str | None = Field(
        default=None, min_length=1, description="Separate search for the second notice in a comparison.",
    )


def search_tool(search: Search, mode: str, k: int):
    @tool(args_schema=Comparison if mode == "decompose" else Query)
    def retrieve_documents(query: str, second_query: str | None = None) -> list[Evidence]:
        """Search the indexed documents for evidence using one concise English query."""
        rankings = [search(query)]
        if second_query:
            rankings.append(search(second_query))
        return interleave(rankings, k)

    return retrieve_documents


def plan(model, retrieval, question: str, mode: str) -> tuple[str, list[str]]:
    limit = 2 if mode == "decompose" else 1
    instruction = (
        "Use retrieve_documents for every factual question, including greetings with a question. "
        "Preserve all entities, dates and constraints. Use English. Do not answer from memory. "
        "Only omit the tool for purely social messages or questions about your capabilities. "
        "Make a single tool call with a concise query (at most 512 characters). "
    )
    if limit == 2:
        instruction += (
            "When asked about two entities, dates or notices, provide BOTH query and second_query "
            "in the same call. Each should target one side and include the shared topic. "
            "Otherwise omit second_query."
        )
    message = model.bind_tools([retrieval], tool_choice="auto").invoke(
        [("system", instruction), ("human", question)]
    )
    calls = message.tool_calls
    fallback = ("fallback", [question])
    if message.invalid_tool_calls or len(calls) > limit:
        return fallback
    if not calls:
        return ("social", []) if _safe_small_talk(question) else fallback
    queries = {}
    for call in calls:
        if call["name"] != retrieval.name:
            return fallback
        try:
            args = retrieval.args_schema.model_validate(call["args"])
        except ValidationError:
            return fallback
        for value in args.model_dump(exclude_none=True).values():
            query = " ".join(value.split())
            if len(query) > 512:
                return fallback
            queries.setdefault(query.casefold(), query)
    if len(queries) > limit:
        return fallback
    return ("split" if len(queries) == 2 else "tool", list(queries.values()))
