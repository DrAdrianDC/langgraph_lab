# Evaluation baseline: Agentic RAG Knowledge Assistant · v0.1.0

This educational LangGraph baseline describes the local implementation and recorded runs. It is not a clinical evaluation or evidence that one routing strategy is superior.

## What a reader can verify

Start with the [complete graph](../README.md#graph) and the [two correction loops](TUTORIAL.md#3-read-the-langgraph-control-flow). Both diagrams are stored in Markdown so readers can inspect them on GitHub without the local editor or a LangSmith account.

- **Search:** [the planner](../src/routing.py) can request one or two searches. Factual requests with no usable tool call fall back to the original question rather than publishing planner text. The [retriever](../src/retriever.py) exposes the same evidence contract for four ranking strategies.
- **Synthesis:** [the graph](../src/graph.py) separates the question, searches, selected evidence and structured draft. A search rewrite cannot silently replace the user's request.
- **Checks:** [the nodes](../src/nodes.py) distinguish passage adequacy from claim verification. The graph can redraft, retrieve again or abstain. A genuine quote is necessary but does not prove semantic support.
- **Sources:** [the renderer](../src/answers.py) derives markers and metadata from cited excerpts, not from a generated bibliography. Only `answered` responses include sources. A caught provider error is different from a lack of evidence.

The [tutorial](TUTORIAL.md) walks through the actual data structures, a withdrawal date, a two-notice comparison and two kinds of abstention.

## Evidence behind the assessment

**Local checks.** In the existing environment, `python -m pip check` reported no broken requirements. The default suite passed 65 tests, including checks of the English release archive and source-specific retrieval defaults. With both optional integrations enabled, all 67 tests passed offline. They verified passage scores for 400 saved rankings, reproduced 100 BM25 searches across two chunkers and exercised real MiniLM retrieval. The only warning concerned deprecated `ast.Str` usage in LangSmith. These checks establish local compatibility and control flow, not hosted CI or live answer accuracy.

**Data.** The pinned snapshot contains 318 distinct notices and four withdrawn records. All positive anchors for the 50-question English dataset were validated in their labeled documents. There are 40 answerable questions, including 12 requiring two sources, and ten abstention cases. Several questions refer to the same notices; distinct questions are not independent samples of the whole FDA domain.

**Retrieval.** Eight runs covered two chunkers and four ranking methods, each with the same 50 questions. This is 400 retrieval evaluations, not 400 independent questions. Both chunkers gave the same aggregate passage Recall@4: dense 81.25%, hybrid 97.5%, BM25 and reranked hybrid 100%. On the 12 two-source cases with recursive splitting, complete evidence was found in 7, 10, 12 and 12 cases respectively. See the [experiment record](../experiments/README.md) for parameters, latency, denominators and the dataset fingerprint.

**Interpretation.** BM25 is the FDA default: many queries include distinctive drug names, dates and study identifiers. The reranker did not improve on its measured recall and had higher observed latency. This does not establish a general ranking winner. The web and generic JSONL adapters retain dense retrieval by default. A new corpus, aliases or questions without explicit drug names may change the outcome.

**End-to-end check.** The final Groq check used BM25 plus `decompose`. `m01` produced two supported citations; `u04` declined an unrecorded lot number; `u05` declined present-day approval status without searching. Three decisions matched three labels. Faithfulness, citation precision and coverage each scored 1.0 on **one judged answer**. One model call lacked usage data, so its case cost is unknown. Neither dataset-wide answer quality nor total inference cost can be inferred from this sample.

## Reproduce the local checks

Use the [installation instructions](../README.md#quick-start). Run from the project directory in a dedicated environment with the default settings. Do not set `FDA_ONCOLOGY_PATH` for the benchmark.

```bash
python -m pip check
python -m pytest -q
python -m experiments.dataset
RUN_FDA_RETRIEVAL=1 python -m pytest -q
```

The dataset command validates and prints the examples. The last command also exercises real MiniLM retrieval, which may require model downloads and several minutes of CPU time. None of these commands needs Groq or LangSmith credentials.

The observed environment was CPython 3.12.12 on macOS x86_64, LangGraph 1.3.6, LangChain 1.7.1, LangSmith 0.18.3, `langchain-groq` 1.2.1, `sentence-transformers` 3.4.1, `transformers` 4.57.6, PyTorch 2.2.2 and NumPy 1.26.4. This is a record of one environment, **not a lockfile**. [requirements.txt](../requirements.txt) leaves some dependencies open. A clean install on another machine and cross-platform support have not been verified.

The archive tests use the [nine recorded runs](../experiments/results/v0.1.0/README.md) and the [pinned FDA snapshot](https://github.com/DrAdrianDC/document_AI_pipelines/blob/0d830a026df6705fd3e3ae1a15924a027d15acda/fda_oncology/Output/fda_oncology.jsonl). The project-local `.gitattributes` preserves LF line endings for the JSONL checksums. Use only public examples for tracing and keep provider keys local.

## What is still open

1. **Portability:** verify installation in a fresh environment before advertising broad platform support. Passing local tests does not imply this project's tests run on GitHub.
2. **Observability:** use the [LangSmith walkthrough](LANGSMITH.md) to confirm actual trace delivery in your workspace. A Mermaid diagram is not a recorded invocation. A saved replay is not a Studio deployment.
3. **Answer quality:** a separate judge call shares the generator's underlying model. Human review is still needed for ambiguous labels, unsupported claims, indication-specific withdrawals and abstention errors. A historical snapshot cannot establish a live regulatory status.
4. **Future routing comparison:** the `direct`, `llm` and `decompose` modes exist, but the matched comparison has not been conducted. Do not attribute raw retrieval scores to the planner or claim that decomposition improves quality on this dataset.
