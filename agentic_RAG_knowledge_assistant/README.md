# Agentic RAG Knowledge Assistant · v0.1.0

This English-only agentic RAG assistant uses LangGraph to search historical FDA Oncology notices, synthesize an answer, and check each claim against the passages it cites. When the evidence is insufficient, the assistant abstains. The CLI treats each question independently, without conversation memory.

**Scope:** This experimental baseline is not a live approval registry, a prescribing guide, or a clinically validated system. Retrieval scores do not measure answer accuracy.

## Getting started

1. [Run the assistant](#quick-start) and inspect the [compiled workflow](#graph).
2. [Follow one question through the code](docs/TUTORIAL.md) from raw notice to verified citations. Try a missing fact and a policy refusal.
3. [Browse the recorded runs](experiments/results/v0.1.0/README.md) or [reproduce the experiments](experiments/README.md) and see why retrieving the right document can still miss the answer.
4. [Inspect the graph and trace one run in LangSmith](docs/LANGSMITH.md). Tracing and dataset publication are separate, optional actions.
5. [Read the baseline assessment](docs/BASELINE.md) for evidence, limitations and open evaluation questions.

## Quick start

Run the commands in this directory (`agentic_RAG_knowledge_assistant/`), not at the root of the containing repository. Use Python 3.12 in an isolated environment. The examples use a POSIX shell.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
cp -n .env.example .env
python -m src.main --version
python -m src.main --query "Hello!"
```

Expected: `Hello! What would you like to look up?` This checks graph initialization and the local route only. No chat key is needed for this greeting, the default tests or retrieval-only experiments.

For document answers, put your own `GROQ_API_KEY` in the **local** `.env`. Only [`.env.example`](.env.example) belongs in Git. No GitHub token or LangSmith key is needed to run the assistant. Existing environment variables override `.env`. If upgrading from the tutorial, check `INGESTION_SOURCE=fda_oncology`. The default model is `groq:openai/gpt-oss-20b`, subject to provider quotas. Groq receives questions and passages even when tracing is off. Never enter identifiable patient information.

```bash
# The FDA adapter defaults to local BM25 retrieval
python -m src.main --query "How many patients with metastatic SCLC were enrolled in lurbinectedin Study B-005?"

# Interactive mode reuses the index but not previous conversations
python -m src.main
```

The FDA defaults are `bm25`, `recursive` (200 tokens, 40 overlap), `decompose` and four passages. The first document query downloads any missing corpus and tokenizer files. BM25 does not require embedding weights. Dense indexing on CPU may take minutes. Each separate CLI process builds a new in-memory index. Restart after changing the corpus or configuration.

## What a cited answer looks like

Question from the benchmark (`m01`): *Which antibodies were combined with adagrasib in 2024 and sotorasib in 2025 for KRAS G12C colorectal cancer?*

> In 2024, adagrasib was combined with cetuximab for KRAS G12C‑mutated colorectal cancer. [1] In 2025, sotorasib was combined with panitumumab for KRAS G12C‑mutated metastatic colorectal cancer. [2]

Sources from that run, abbreviated here:

1. [FDA: adagrasib with cetuximab, June 21, 2024](https://www.fda.gov/drugs/resources-information-approved-drugs/fda-grants-accelerated-approval-adagrasib-cetuximab-kras-g12c-mutated-colorectal-cancer).
2. [FDA: sotorasib with panitumumab, January 16, 2025](https://www.fda.gov/drugs/resources-information-approved-drugs/fda-approves-sotorasib-panitumumab-kras-g12c-mutated-colorectal-cancer).

This [recorded example](experiments/results/v0.1.0/end_to_end/bm25-decompose/rows.jsonl) used `bm25` and `decompose`. The CLI also prints the chunk ID and excerpt for each reference. Model outputs and rankings can vary.

## Graph

The `v0.1.0` graph has nine application nodes and 20 directed edges including `START` and `END`. GitHub renders this Mermaid diagram directly. Follow the [worked example](docs/TUTORIAL.md#3-read-the-langgraph-control-flow) to see which branches a single request takes.

```mermaid
flowchart TD
    S([START]) --> R{route_request}
    R -->|exact social message| E([END])
    R -->|scope restriction| A[abstain]
    R -->|direct mode| T[retrieve]
    R -->|llm or decompose| P{plan_search}
    P -->|safe small talk| E
    P -->|tool or factual fallback| T
    T --> G{grade_evidence}
    G -->|adequate| D[draft_answer]
    G -->|insufficient and retries left| W[rewrite_query]
    G -->|out of scope or exhausted| A
    W -->|new query| T
    W -->|invalid or repeated| A
    D --> V{verify_answer}
    V -->|missing evidence and retries left| W
    V -->|repair available| D
    V -->|conflict or exhausted| A
    V -->|verified| F[finalize_response]
    A --> E
    F --> E
```

`src/graph.py` compiles the graph. `src/nodes.py` keeps the original `question` separate from search strings, round counters, selected passages, feedback and the draft. The public graph output is `{"final": FinalResponse}`. `src.main.run_query` returns that response or a sanitized `error`. Other statuses are `direct`, `answered`, `insufficient_evidence` and `out_of_scope`. Only `answered` carries sources.

1. **Route.** Exact greetings, thanks, help and farewells need no provider, index or API key. The selected adapter can reject explicit out-of-scope requests locally. A greeting followed by a factual question is not an exact greeting.
2. **Plan.** `ROUTING_MODE=decompose` (default) binds `retrieve_documents` with `tool_choice="auto"`. The model can request one query or two complementary queries in one turn. `llm` permits one query; `direct` skips planning and searches the original question. When the model omits the tool, only restricted conversational language may receive a fixed local reply. Missing factual calls, unknown tools and invalid arguments fall back to the original question. Provider failures are errors, not evidence. No free-form planner answer reaches the user.
3. **Retrieve and grade.** The tool returns typed `Evidence`, not flattened content. Two ranked lists are interleaved, deduplicated by chunk ID and capped at `RETRIEVER_K=4` total. The grader checks whether the passages answer all parts of the original question and selects useful IDs. A rewrite replaces the previous evidence, clears the draft and cannot repeat an earlier query. `MAX_RETRIES=2` allows three retrieval rounds, at most four searches with decomposition.
4. **Draft and verify.** Each claim must cite selected IDs with verbatim excerpts. `src/answers.py` checks IDs and quote membership after whitespace normalization. A separate model call checks entailment, attribution, completeness, conflicts and policy. Missing evidence can trigger a new search; a repairable draft gets at most `MAX_REPAIRS=1` revision per question and must pass verification again. Failure never enables an unchecked answer.
5. **Render.** Only verified claims are numbered. Titles, URLs, dates, warnings and chunk IDs come from source metadata. There is no final model rewrite. A valid quote does not guarantee a correct inference; semantic checking remains fallible.

## Replaceable units

- **Ingestion:** `src/ingestion/registry.py` selects `fda_oncology`, `web` (tutorial pages or `SOURCE_URLS`) or `jsonl` (`INGESTION_PATH`). Return LangChain documents with unique `doc_id` and `source`. Optional fields include `title`, `url`, `date`, `status` and `warning`. Generic JSONL accepts `content`, `page_content` or `text` and prefers `doc_id`, `rag_id`, then `id`. Supply stable IDs to survive reordering.
- **Chunking:** `src/chunking.py` uses a local tokenizer. `CHUNK_STRATEGY=recursive` targets 200 tokens with 40 overlap and prefers separators. `paragraphs` packs adjacent lines with no overlap and splits oversized lines at sentence boundaries where possible. Neither strategy requires chat inference. The splitter itself is not English-specific.
- **Embeddings:** `src/config.py` defaults to normalized local `sentence-transformers/all-MiniLM-L6-v2`. Set `TOKENIZER_MODEL` and `ENCODER_WINDOW` appropriately when swapping encoders. MiniLM has a 256-token window including special tokens.
- **Retrieval:** `src/retriever.py` and `src/ranking.py` implement one `str -> list[Evidence]` contract. FDA uses `bm25`; other adapters default to `dense` with `InMemoryVectorStore`. Set `RETRIEVAL_MODE` to override the choice. `hybrid` combines the first `CANDIDATE_K=12` candidates from each ranker using reciprocal rank fusion (constant 60). `rerank` scores the fused pool with `cross-encoder/ms-marco-MiniLM-L-2-v2` on CPU before returning the top matches.
- **Chat:** `LLM_MODEL`, `get_chat_model` and `invoke_structured` in `src/config.py` isolate provider setup. Planning requires tool calling; select `direct` for a model with structured output but no automatic tool routing. English prompts and verification target English prose. There is no language detection or translation service.

## Corpus and limits

The [pinned JSONL](https://github.com/DrAdrianDC/document_AI_pipelines/blob/0d830a026df6705fd3e3ae1a15924a027d15acda/fda_oncology/Output/fda_oncology.jsonl) contains 318 distinct notices dated January 8, 2020 through December 4, 2025, including four marked `withdrawn`. The adapter verifies SHA-256 on download and reload under `data/cache/`. `FDA_ONCOLOGY_PATH` accepts a trusted local v2.1 copy with schema checks but no pinned hash. Review snapshot dates, withdrawals, labels and tests together when updating the revision.

`date` refers to the original announcement. Withdrawal updates may have a different date and apply only to one indication. `active` does not establish present approval. Quotes are checked against the indexed snapshot, not today's website. Explicit present-status and personal-treatment requests are declined; local rules and model policy cannot recognize every paraphrase.

## Tests and experiments

```bash
# Scripted model and retrieval tests: no external credentials
python -m pytest -q
# Optional integration: verify saved passage scores, replay BM25 and test MiniLM
RUN_FDA_RETRIEVAL=1 python -m pytest -q
# Local search only: 50 queries per retrieval method
python -m experiments.run --retrieval bm25 dense hybrid rerank
```

On 40 answerable questions, passage Recall@4 was 81.25% for dense, 97.5% for hybrid, and 100% for both BM25 and reranked hybrid. Ten negative cases have no target passage. Only three cases were checked end to end in the final smoke run; one produced an answer for semantic judging. No routing comparison has been completed. See the [experiment guide](experiments/README.md) for denominators and limitations.

## Acknowledgments

The initial retrieval, grading, and query rewriting workflow was based on the [LangGraph agentic RAG tutorial](https://docs.langchain.com/oss/python/langgraph/agentic-rag).
