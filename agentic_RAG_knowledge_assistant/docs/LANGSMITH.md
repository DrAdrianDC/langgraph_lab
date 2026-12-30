# Inspect the graph and trace one question · v0.1.0

Run commands from `agentic_RAG_knowledge_assistant/` after the [quick start](../README.md#quick-start). Start with a public question. A trace can include the original input, retrieved text, model outputs, rejected drafts, intermediate state and provider errors, even when the CLI hides them.

## 1. Choose the view you need

- **Graph topology:** every possible edge, including retries and abstention. Use the [README diagram](../README.md#graph) or print the compiled graph below. No keys, model call or hosted service required.
- **Execution trace:** the nodes, tool runs and model calls actually reached by one request. This requires LangSmith tracing. A successful first attempt will not show an unvisited rewrite branch.
- **Experiment:** saved per-case metrics associated with a versioned dataset. Publishing a replay is a separate write; it does not reconstruct a historical graph trace.

This folder ships a Python CLI and a graph factory, not a configured LangGraph development server. Enabling tracing does **not** start an interactive Studio session. You do not need Studio to inspect the compiled topology or send traces.

```bash
LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false python -c \
  'from src.graph import get_graph; print(get_graph().get_graph().draw_mermaid())'
```

The first `get_graph()` returns the configured compiled application. Its `get_graph()` method returns the drawable topology. The command prints Mermaid text, not an image. Compare the nine application nodes with [src/graph.py](../src/graph.py).

## 2. Set credentials locally

Copy [`.env.example`](../.env.example) to `.env` only if you do not already have one. Use your own values in that file, never in documentation, Git, screenshots or published examples.

```dotenv
GROQ_API_KEY=<your-local-groq-key>
LANGSMITH_API_KEY=<your-local-langsmith-key>
LANGSMITH_PROJECT=fda-oncology-baseline
LANGSMITH_TRACING=false
```

If your account requires a specific endpoint or workspace, set `LANGSMITH_ENDPOINT` or `LANGSMITH_WORKSPACE_ID` accordingly. Check for conflicting exported environment variables: they take precedence over `.env`. Restart the CLI after editing configuration.

The default above keeps interactive tracing off. The next commands opt in explicitly. No GitHub credentials are required for this step.

## 3. Check tracing without spending Groq quota

```bash
LANGSMITH_TRACING=true python -m src.main --query "Hello!"
```

In [LangSmith](https://smith.langchain.com/), open the tracing project named by `LANGSMITH_PROJECT`. Look for the recent graph invocation with input `Hello!`. Inspect `route_request` and the final `direct` response. There should be no retrieval tool and no chat-model generation. This checks the tracing path, not the document pipeline.

## 4. Trace a document question with a known reference

```bash
python -m experiments.run --full --trace --strategy recursive \
  --routing decompose --retrieval bm25 --ids m01
```

This is one benchmark case, not a routing comparison. It uses Groq and sends live traces. The runner explicitly controls tracing with `--trace`, even if the CLI default in `.env` is false. It supplies `case_id=m01` and `project_version=v0.1.0` in graph metadata. The runner prepares its index before the per-case timer starts; a cold CLI invocation may take longer.

Open the root run by question or metadata. Follow these checks in execution order:

1. **`route_request`** — the question should reach planning. It is neither a standalone greeting nor a request for present-day approval.
2. **`plan_search`** — inspect the model's tool arguments and `plan_kind`. The recorded run used `split`, with separate queries for adagrasib in 2024 and sotorasib in 2025. `tool` indicates a single query; `fallback` indicates that the original input was used instead. Model decisions can vary.
3. **`retrieve`** — expand `retrieve_documents` and inspect `executed_queries`, `rounds` and `evidence`. A single tool invocation may execute two searches. Expect at most four distinct chunk IDs in the merged round. The local ranking functions are not separate LangGraph nodes.
4. **`grade_evidence`** — check `outcome` and `selected`. With an adequate verdict, confirm that both sides of the question can be answered. Otherwise inspect `feedback` and the next edge.
5. **`draft_answer`** — compare every claim's `evidence_id` and quote with the current selected passages. A draft is not a final answer.
6. **`verify_answer`** — inspect the structured model output when present, then the node's `outcome`. A malformed citation can fail locally before a verifier model call. `repair` returns to drafting; missing evidence can lead to a rewrite; a conflict or exhausted budget leads to abstention.
7. **`finalize_response`** — compare the final `[1]` and `[2]` markers to the numbered quotes, dates and URLs. A correct answer must not swap the two combinations. The finalizer is deterministic; it does not call the model.

Open `rows.jsonl` in the local directory printed by the command. Compare `plan_kind`, `queries`, `retrieved`, `response` and `scores` to the trace or to the [recorded examples](../experiments/results/v0.1.0/end_to_end/bm25-decompose/rows.jsonl). `searches` counts individual queries and `retrieval_rounds` counts merged sets. Neither is the same as `llm_calls`. The saved row is a summary, not a complete event log. New local runs are ignored by Git and do not replace the published benchmark.

## 5. Check that abstentions are visible

```bash
python -m experiments.run --full --trace --retrieval bm25 \
  --routing decompose --ids u04 u05
```

- `u04` asks for an unrecorded lot number. In the saved run, the agent searched and returned `insufficient_evidence`. If a rewrite occurs, check that it preserves the question and replaces stale passages.
- `u05` asks for current approval status. Expect `route_request → abstain`, `out_of_scope`, no retrieval and no chat calls. The full benchmark still initializes the model client and index before running the cases.

Both responses should have empty `sources`. A provider error is not a correct abstention. For deterministic examples of retries and repairs, see [tests/test_nodes.py](../tests/test_nodes.py).

## 6. Know what leaves the machine

- `python -m experiments.run --retrieval bm25 --ids m01` performs local retrieval only, after any initial public downloads. No live graph trace or chat generation.
- `--full` enables the agent. `--judge` adds a separate semantic assessment **only for answered cases**; it is not the production `verify_answer` node. With tracing on, the judge input can include the reference answer.
- `--trace` enables runner tracing. Omitting it disables runner tracing. For `python -m src.main`, use `LANGSMITH_TRACING` instead.
- [Publishing saved runs](../experiments/README.md#4-langsmith) uploads data and scores. On first publication, the publisher creates the complete 50-example dataset even for a small run, then evaluates only the selected rows. Never publish a directory before checking its contents.

If no trace appears, check the command's tracing switch, key, workspace, endpoint, project name and time range. If `m01` never reaches the first node, check the Groq configuration, snapshot validation and tokenizer download: experiment setup happens before the graph runs. A replay in the evaluation area will not show the original tool and verifier calls.

Return to [the tutorial](TUTORIAL.md) or [baseline assessment](BASELINE.md).
