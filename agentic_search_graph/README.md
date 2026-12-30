# Agentic Search Graph

![Tests](https://github.com/DrAdrianDC/langgraph_lab/actions/workflows/test.yml/badge.svg)

A conversational web search agent built with LangGraph. GPT-OSS 120B (`openai/gpt-oss-120b`) runs on Groq and decides whether to answer directly or call Tavily. Use the Streamlit chat or the CLI to ask questions in English or Spanish and follow up within the same session.

For questions about a fixed collection of documents with claim-level citation checks, see the [Agentic RAG Knowledge Assistant](../agentic_RAG_knowledge_assistant/README.md).

## Quick start

From the [repository root](../README.md), enter this project and create a separate environment. These commands use Python 3.11, the version used by the [test workflow](../.github/workflows/test.yml), and a POSIX shell.

```bash
cd agentic_search_graph
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

For a live session, set `GROQ_API_KEY` and `TAVILY_API_KEY` in the local `.env` using your [Groq](https://console.groq.com) and [Tavily](https://app.tavily.com) accounts. Never commit keys. Groq receives the conversation context and Tavily receives search queries.

Choose one interface:

```bash
# Browser chat
python -m streamlit run app.py

# Terminal chat (type quit or exit to stop)
python -m src.langgraph_agent
```

## Try a conversation

1. Ask **“What is a state graph?”** The model can answer a general concept directly.
2. Ask **“What parameters does LangGraph's `StateGraph.add_conditional_edges` accept? Link to the documentation.”** The prompt asks the model to search for version-specific API details. Open a returned link to check the signature.
3. Follow up with **“Summarize those parameters in one sentence.”** The session keeps the previous turn. Select **New conversation** in Streamlit to start a separate thread.

Search is a model decision, not a guaranteed step. Inspect the terminal for `LLM chose tool: tavily_search` to confirm a search was requested. A displayed link is not proof that every claim is supported.

## Graph and memory

![ReAct graph with an LLM node, a tool loop and a direct exit](docs/graph.png)

The `llm` node can finish the turn or request tools. The `tools` node adds results to the message history and returns control to `llm`. Only the `query` argument is exposed to the model. For recent events, the search wrapper adds dates and tries progressively broader searches if the provider rejects a request.

Streamlit and the CLI use `MemorySaver` for in-process conversation history. The default `MAX_HISTORY_TOKENS=8000` limits the estimated history sent to the model, not the total request or stored conversation. The [Studio entry point](langgraph.json) leaves checkpointing to the platform.

See the [architecture guide](docs/ARCHITECTURE.md) for routing, date filtering, failure paths and how Streamlit selects links.

## Tests and diagram export

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests mock Groq and Tavily before importing the graph, so no live credentials are needed. They exercise routing, memory, date handling and source parsing. They do not measure live search accuracy.

With the live environment configured, run `python visualize_graph.py` to regenerate `docs/graph.png`. The script prints Mermaid syntax if PNG rendering fails.

## Repository layout

| Path | Description |
|------|-------------|
| `src/langgraph_agent.py` | Agent state, graph nodes, router, compiled graph, CLI |
| `app.py` | Streamlit UI, agent invocation, answer and source rendering |
| `visualize_graph.py` | Exports the graph diagram to PNG or Mermaid fallback |
| `docs/ARCHITECTURE.md` | Graph behavior, search fallbacks and limitations |
| `tests/` | Mocked agent and UI tests |
| `requirements.txt` | Dependencies |
| `langgraph.json` | LangGraph CLI/Studio configuration |
