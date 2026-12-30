# Agentic Search Graph: architecture

The [web search agent](../README.md) uses GPT-OSS 120B through `ChatGroq` (`openai/gpt-oss-120b`, `temperature=0`). LangGraph controls the conversation loop. Tavily supplies web results only when the model requests a tool. Streamlit and the CLI share the same graph definition.

## Follow a request through the graph

Consider the question *“What changed in the latest LangGraph release?”* The following is an example path, not a recorded model response.

1. The caller submits the user message. `AgentState.messages` uses `add_messages` to combine new messages with any existing thread history.
2. `call_model` selects recent history, prepends a dated system message and calls the model with `tavily_search` bound.
3. `should_continue` checks the last assistant message. With no `tool_calls`, the graph goes directly to `END`. With tool calls, it routes to `tools`.
4. `call_tool` processes each request and returns a `ToolMessage` with the matching `tool_call_id`. This lets the model associate each result with the right request.
5. The `tools` node returns to `llm`. The model sees the results and can answer or request another search. The graph has no separate relevance grader or final claim verifier.

See the [graph implementation](../src/langgraph_agent.py) and [diagram](graph.png). The [document assistant](../../agentic_RAG_knowledge_assistant/README.md#graph) uses a different graph with explicit verification and abstention.

## What triggers a search?

`_build_system_prompt()` fills `_SYSTEM_PROMPT_TEMPLATE` with the current local date. It asks the model to match the user's language, answer stable general questions directly and look up recent events, prices, forecasts or version-specific API details. The prompt requests a sources section when search results are used.

These are model instructions, not routing rules. `should_continue` checks for tool calls, not the subject of the question. In particular, the freshness helpers below run **after** a tool call and inspect the model's query, not the original user message.

## Search, dates and fallback behavior

The model can pass only `query` to the `StructuredTool` named `tavily_search`. The wrapper controls optional parameters such as `topic` and date ranges so the model cannot supply unsupported values. The Tavily client requests up to three results per call.

- **Ordinary query:** `_run_tavily_search` sends the query without a date filter.
- **Recent query:** `_wants_fresh_results` checks English and Spanish cues. `_enrich_query_for_freshness` resolves relative dates such as “yesterday” and “ayer” using local time. It can append a date and add “final score” to sports searches.
- **Retries on exceptions:** the wrapper first requests news with explicit start and end dates, then tries `time_range="week"`, then a query without a date filter. An empty result alone does not trigger a retry. The last fallback adds a warning to dictionary responses.
- **Date filtering:** `_filter_stale_results` removes entries older than the cutoff when other entries remain. Undated entries are retained. If every result is stale, the original list is returned. A result passing through this wrapper is not necessarily current.

If Tavily raises an exception and the wrapper has no remaining fallback, it returns a JSON error to the model. `call_tool` separately handles unknown tool names and exceptions that escape tool invocation. It returns an error message for each failed call rather than treating the error as evidence.

## Conversation memory and request size

The module exports `workflow` (the graph definition) and `agent` (compiled without a checkpointer). The caller determines how history survives between turns.

- **Streamlit:** [app.py](../app.py) stores a `MemorySaver`-backed agent and a UUID thread ID in `st.session_state`. Each turn submits only the new message. **New conversation** selects a fresh thread and clears the visible chat; it does not delete previous checkpoints.
- **CLI:** `__main__` creates its own `MemorySaver` and reuses thread `"1"` for the process. Exiting the program ends that in-memory history.
- **LangGraph dev / Studio:** [langgraph.json](../langgraph.json) points `my_graph` to the module-level `agent`. The runtime supplies persistence.

`call_model` uses `trim_messages` with `strategy="last"`, `start_on="human"` and approximate token counting. `MAX_HISTORY_TOKENS` defaults to `8000`, with a minimum of `512`. Trimming affects only the history sent on this call. It does not delete stored messages or account for the system prompt and tool definitions, so provider limits can still apply.

## Where the links come from

Streamlit renders the final message with `_last_message_to_text`. If `_assistant_already_included_sources` does not recognize a sources or references heading, the UI can append a fallback list. `_extract_tavily_sources` reads tool result JSON and deduplicates links by URL.

The extractor scans the returned thread history. On a follow-up, it may include a link from an earlier turn. These links show what the agent retrieved, not which passage supports each claim. The CLI prints the model's answer without the Streamlit fallback.

## How to verify the behavior

Run the [test commands](../README.md#tests-and-diagram-export). [Agent tests](../tests/test_agent.py) exercise the direct path, tool loop, memory and date helpers. [UI tests](../tests/test_app.py) cover thread isolation, answer formatting and source extraction. The tests use mocked clients, so a passing suite does not verify current web results or model decisions.
