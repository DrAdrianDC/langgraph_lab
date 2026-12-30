# LangGraph Lab

A collection of autonomous agents and agentic workflows built with **LangGraph**, focusing on state management, tool usage, and structured reasoning.

This repository serves as a modular playground for production-grade AI architectures, from real-time research agents to complex multi-step reasoning systems.

## Projects

### [Agentic Search Graph](./agentic_search_graph/README.md)

*Example: “What changed in the latest LangGraph release? Link to the release notes.”*

GPT-OSS 120B on Groq decides whether to answer directly or search the web with Tavily. The ReAct loop returns search results to the model, which can search again or answer. Streamlit and the CLI keep conversation history within a session. The agent supports English and Spanish.

The UI can display links from search results. It does not verify each claim against a quoted passage.

[Quick start](./agentic_search_graph/README.md#quick-start) · [Graph, memory and sources](./agentic_search_graph/docs/ARCHITECTURE.md)

### [Agentic RAG Knowledge Assistant](./agentic_RAG_knowledge_assistant/README.md) · v0.1.0

*Example: “How many patients with metastatic SCLC were enrolled in lurbinectedin Study B-005?”*

This English-only CLI searches a snapshot of 318 FDA Oncology notices. GPT-OSS 20B on Groq plans searches and drafts an answer. The graph grades the passages, checks claims against cited excerpts and can retry or abstain. Each question starts a new turn without conversation memory.

BM25 is the default for this corpus. The experiments compare it with dense MiniLM search, hybrid retrieval and local reranking. LangSmith tracing is optional.

[Quick start](./agentic_RAG_knowledge_assistant/README.md#quick-start) · [Graph](./agentic_RAG_knowledge_assistant/README.md#graph) · [Worked example](./agentic_RAG_knowledge_assistant/docs/TUTORIAL.md) · [LangSmith](./agentic_RAG_knowledge_assistant/docs/LANGSMITH.md)

## What the RAG benchmark measures

The [50 English questions](./agentic_RAG_knowledge_assistant/experiments/fda_english.jsonl) include 40 with labeled evidence and 10 where the assistant should abstain. On the 40 answerable questions, BM25 and reranked hybrid search both retrieved all required evidence in the first four passages. Hybrid search scored 97.5% passage Recall@4 and dense search scored 81.25%.

These are **retrieval scores**, not answer accuracy. The separate end-to-end check covered three questions, only one of which produced a cited answer. The snapshot is for learning, not clinical advice or current regulatory status.

[Inspect the recorded runs](./agentic_RAG_knowledge_assistant/experiments/results/v0.1.0/README.md) · [Reproduce the experiments](./agentic_RAG_knowledge_assistant/experiments/README.md)

## Running the projects

Each directory has its own dependencies, `.env.example`, tests and setup instructions. Create a separate virtual environment in each directory and run commands from inside the project you choose.

- `agentic_search_graph/` — use Python 3.11, Groq and Tavily for live searches.
- `agentic_RAG_knowledge_assistant/` — use Python 3.12. Retrieval-only experiments need no provider keys. Document answers use Groq by default.

Keep credentials in the project's local `.env`. Both default test suites run without live API keys.

## License

[MIT License](./LICENSE)
