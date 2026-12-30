# From a document to a verified answer · v0.1.0

This walkthrough teaches the current application, not a proposed architecture. Start with the [quick start](../README.md#quick-start). Run every command from `agentic_RAG_knowledge_assistant/` with its virtual environment active. The first three exercises do not need Groq or LangSmith. Downloading public data and tokenizers may require internet access.

The central question is: **what evidence is sufficient to publish a particular statement?** A highly ranked document, a plausible answer and a genuine URL are three different things.

## 1. Read a notice before asking a model

Consider `w01`: *On what date was the final withdrawal of infigratinib approval for cholangiocarcinoma announced?*

Read the notice directly. This example uses the label to locate the expected document for inspection. The assistant itself never receives the labels.

```bash
python - <<'PY'
from experiments.dataset import cases
from src.ingestion.fda_oncology import FdaOncologySource

case = next(c for c in cases() if c["id"] == "w01")
doc_id, anchor = next(iter(case["evidence"].items()))
documents = FdaOncologySource().load()
notice = next(doc for doc in documents if doc.metadata["doc_id"] == doc_id)
print(notice.metadata["date"], notice.metadata["status"])
print(notice.page_content[:210])
assert anchor in notice.page_content
PY
```

The metadata says `2021-05-28 withdrawn`. The text begins `UPDATE: On May 16, 2024, the FDA announced the final withdrawal ...`. The first date is the original notification date. The second is the date the question asks for. A system that copies metadata into an answer without reading the update can produce a real URL and a wrong answer.

[FdaOncologySource](../src/ingestion/fda_oncology.py) checks the pinned file's SHA-256, validates the v2.1 records and normalizes dates. It preserves the upstream `rag_id` as `doc_id`. It also supplies the scope rules, prompt policy and historical notice. A withdrawal applies to the specified indication; the data do not establish the current status of every use of a drug.

## 2. Inspect what retrieval actually returns

The [chunker](../src/chunking.py) splits each document independently. Recursive splitting targets 200 tokenizer tokens with 40 overlap. Paragraph packing keeps adjacent lines together within 200 tokens and splits oversized lines without overlap. Neither algorithm is itself language-specific. The project targets English because of the corpus, models, prompts and evaluation set.

Every chunk gets a locator: `parent document ID : one-based position : text digest`. A different split can produce different chunk IDs. The benchmark therefore labels **document IDs and literal excerpts**, not chunk positions.

Try one case without paying for inference:

```bash
python -m experiments.run --strategy recursive --retrieval bm25 --ids f07
```

The command validates the benchmark, prepares the local index and prints a results directory. Open its `rows.jsonl`. `retrieved` contains an outer list of rounds and an inner list of ranked chunk IDs. `scores.recall_at_4` measures whether the labeled text occurred in the top four chunks of the correct document. It does not measure answer quality.

To see the passages themselves, run the same retrieval through the Python interface:

```bash
python - <<'PY'
from experiments.dataset import cases
from src.ingestion.fda_oncology import FdaOncologySource
from src.retriever import SearchIndex, DocumentSearch

index = SearchIndex(FdaOncologySource(), strategy="recursive")
search = DocumentSearch(index, mode="bm25", k=4)
case = next(c for c in cases() if c["id"] == "f07")
for rank, hit in enumerate(search(case["question"]), 1):
    anchor = case["evidence"].get(hit.doc_id)
    print(rank, hit.chunk_id, "anchor found:", bool(anchor and anchor in hit.text))
    print(hit.text[:180])
PY
```

In the recorded run, the first two hits were different chunks of the same Sonalleve notice. Only the first contained the target phrase `osteoid osteoma in the extremities`. The dense baseline found the second chunk but not the first. [Reproduce that comparison](../experiments/README.md#worked-example-the-right-document-but-the-wrong-passage).

### Why the graph does not care which ranker won

[DocumentSearch](../src/retriever.py) implements `search(query) -> list[Evidence]`. Each result keeps text, a source, document and chunk IDs, and available citation metadata. The graph sees the same data regardless of the ranking method.

- `bm25` (FDA default): reward matching terms, especially rare ones, using local postings. No document embeddings are built. The chunker still needs its tokenizer.
- `dense` (default for other adapters): embed the query with local MiniLM and search `InMemoryVectorStore`.
- `hybrid`: look at 12 candidates from each method by default. [Reciprocal rank fusion](../src/ranking.py) adds `1 / (60 + rank)` per list for each unique chunk. The two raw score scales need not agree.
- `rerank`: take the fused pool of up to 12, score each query–passage pair with a local cross-encoder and keep the best four. A passage absent from that pool cannot be rescued by the cross-encoder.

`RETRIEVER_K` controls the CLI result budget. The benchmark fixes it at four. The index is cached in the CLI process, not persisted between processes. Compare the [archived rankings](../experiments/results/v0.1.0/README.md): BM25 matched the reranker's passage recall on these FDA questions without loading an embedding model or cross-encoder. Use `RETRIEVAL_MODE` to test another method without changing the graph.

## 3. Read the LangGraph control flow

Open [the diagram](../README.md#graph) beside [build_graph](../src/graph.py). `StateGraph` defines the possible transitions. `add_edge` always follows the same path; `add_conditional_edges` chooses a destination after a node updates state. A node returns a partial update, not a new chat transcript.

Here is the same graph organized around the **two different correction loops**. Follow `rewrite_query` back to retrieval when the evidence is missing. Follow the shorter return from `verify_answer` to `draft_answer` when the evidence is sufficient but a claim or citation needs repair.

```mermaid
flowchart TD
    S([START]) --> R{route_request}
    R -->|greeting or help| E([END])
    R -->|policy| A[abstain]
    R -->|llm or decompose| P{plan_search}
    R -->|direct retrieval| T[retrieve]
    P -->|safe small talk| E
    P -->|tool or fallback| T
    T --> G{grade_evidence}
    G -->|insufficient| W[rewrite_query]
    G -->|out of scope or exhausted| A
    W -->|new query| T
    W -->|invalid or repeated| A
    G -->|adequate| D[draft_answer]
    D --> V{verify_answer}
    V -->|missing evidence| W
    V -->|repair draft| D
    V -->|conflict or exhausted| A
    V -->|verified| F[finalize_response]
    F --> E
    A --> E
```

The default budget allows two rewrites and one draft repair. Both loops stop at `abstain` when their respective budget is exhausted. The graph shows all possible paths; a [LangSmith trace](LANGSMITH.md) shows one execution.

Run these two requests without Groq:

```bash
python -m src.main --query "Hello!"
python -m src.main --query "Is the repotrectinib indication for NTRK fusion-positive solid tumors still approved today?"
```

The first goes from `route_request` straight to `END` with a fixed reply. The second goes to `abstain` because a historical snapshot cannot establish present status. Neither needs a retrieval or a model call. By contrast, `Hello, when was infigratinib approval withdrawn?` is not a standalone greeting.

### What changed from the original tutorial?

The tutorial's message history is convenient for an open chat. This graph uses explicit state because a search query is not a substitute for the user's question. Inspect [RAGState and Nodes](../src/nodes.py):

- `question` remains the original request. `queries` holds the next search plan; `executed_queries` records the current round and `searches` holds the history.
- `evidence` maps round-local integer IDs to full passages. `selected` is the subset chosen by the grader. ID `1` can refer to a different passage after a rewrite; it is not a public citation number.
- `draft`, `feedback`, `outcome`, `rounds` and `repairs` control the verification and retry loops. Only `final` is returned by the compiled graph's public output schema.

## 4. Run a two-document question

Set `GROQ_API_KEY` in your local `.env`. Leave tracing off unless following the [LangSmith tutorial](LANGSMITH.md). This command sends the question and retrieved material to Groq. Use only public sample questions.

```bash
INGESTION_SOURCE=fda_oncology RETRIEVAL_MODE=bm25 ROUTING_MODE=decompose \
python -m src.main --query "Which antibodies were combined with adagrasib in 2024 and sotorasib in 2025 for KRAS G12C colorectal cancer?"
```

### Plan: one model decision can request two searches

[plan](../src/routing.py) binds `retrieve_documents` with automatic tool choice. In the saved `m01` run, the model proposed:

```text
query:        2024 adagrasib KRAS G12C colorectal cancer antibody combination
second_query: 2025 sotorasib KRAS G12C colorectal cancer antibody combination
```

The planner can return a single search instead. The application checks the tool name, argument types, query length, duplicates and count. It never treats free-form planner text as a factual answer. A missing tool call on a factual request falls back to the original question. A provider outage is a technical error, not a no-tool decision.

`retrieve` invokes the tool with validated arguments. The lists are interleaved by rank and deduplicated by chunk ID until there are four passages total. Two searches in one round do not consume a rewrite or give the model eight passages. `ROUTING_MODE=llm` limits the planner to one query; `direct` skips the planner but still grades and checks the answer.

### Grade: can these passages answer the entire question?

`grade_evidence` compares the passages with the **original** question. A passage about adagrasib alone cannot support both parts of `m01`. A valid `adequate` grade selects a nonempty subset of existing IDs. Empty retrieval or invalid selections count as insufficient. An out-of-scope grade leads to abstention.

When information is missing, `rewrite_query` receives the original question, previous searches and feedback. A valid new query goes straight to `retrieve`. A repeated, empty or overlong rewrite is rejected. Old passages and the draft are cleared. This prevents stale citations but can lose evidence for one side of a comparison.

### Draft: separate facts from their provenance

`draft_answer` uses [structured output schemas](../src/schemas.py). Each `Claim` has text and one or more `Reference` objects. A reference contains a local evidence ID and a contiguous quote. The model does not assign final citation numbers, write links or attach all top-ranked documents as a bibliography.

### Verify: distinguish a real quote from a supported claim

1. [attribution_error](../src/answers.py) checks claim count, required references, selected IDs and verbatim quote membership after normalizing whitespace. A fabricated quote fails before the semantic verifier runs.
2. A separate [verification prompt](../src/prompts.py) checks the original question, the draft and the current evidence. The model must return an ordered check per claim. Each claim must be supported and correctly attributed, and the answer must be complete without policy violations or unresolved conflicts.
3. Missing evidence can trigger a new search. If the evidence is sufficient but the draft is repairable, the graph redrafts and verifies again. Default limits are two rewrites and one repair **per question**. Reaching a limit never turns a rejection into an answer.

For example, copying an authentic quote from the 2024 notice under a claim about the 2025 combination could pass a string check. The semantic check is intended to catch that mismatch. It uses the same underlying model as the drafter and can be wrong.

### Finalize: inspect the output

`finalize_response` is reachable only after a verified verdict. `render_answer` numbers excerpts by first use, deduplicating `(chunk_id, normalized quote)`. It takes titles, dates and URLs from source metadata. There is no final paraphrasing call.

For `m01`, check that the 2024 statement cites adagrasib with cetuximab and the 2025 statement cites sotorasib with panitumumab. Compare each quote to the statement it accompanies. The [recorded example](../README.md#what-a-cited-answer-looks-like) is one possible output, not a guarantee.

## 5. Test failure paths deliberately

Ask for a missing detail, not just another known fact:

```bash
RETRIEVAL_MODE=bm25 python -m src.main --query "What was the lot number of the first vial of lurbinectedin used in Study B-005?"
```

The saved `u04` run found related material but returned `insufficient_evidence` without sources. Compare this with `u05`, where the question was disallowed before searching. An `error` is different again: the request failed technically, and the single-query CLI exits with code 1.

To exercise edge cases without repeatedly calling Groq:

```bash
python -m pytest -q tests/test_nodes.py -k "negative_grades or invalid_references or two_tool_calls or missing_evidence"
```

These tests use scripted model outputs with the compiled graph. They check control flow, not the factual accuracy of a live model.

## 6. Adapt the template to another corpus

Start with the smallest change. Supply an existing, trusted English JSONL file **outside the repository**. Each line needs text (`content`, `page_content` or `text`). Prefer a stable explicit `doc_id`, `rag_id` or `id`. Optional `source`, `title`, `url`, `date`, `status` and `warning` support attribution.

```json
{"doc_id":"guide-01","source":"public-guide","title":"Library hours","text":"The library opens at 9 a.m. on weekdays."}
```

```bash
INGESTION_SOURCE=jsonl INGESTION_PATH=/absolute/path/to/public-guide.jsonl \
RETRIEVAL_MODE=bm25 python -m src.main --query "When does the library open on weekdays?"
```

For a different format, implement the ingestion interface and register a zero-argument adapter in [registry.py](../src/ingestion/registry.py). Supply a domain-specific policy if needed. The generic JSONL source does not inherit the FDA policy. Revisit chunk boundaries and encoder limits, build a new evaluation set and restart the CLI. The FDA benchmark intentionally keeps its own pinned source; switching the CLI adapter does not relabel it.

**Next:** [inspect a trace](LANGSMITH.md), [reproduce the experiments](../experiments/README.md) or [review the baseline](BASELINE.md).
