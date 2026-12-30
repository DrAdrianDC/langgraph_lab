# FDA Oncology experiments · v0.1.0

Run from the project root with the virtual environment active. Retrieval-only runs require no Groq key and do not publish anything. The first run may download public models and the snapshot. Remove `FDA_ONCOLOGY_PATH` from the environment and `.env`: these labels refer only to the pinned FDA revision.

Start with the [guided walkthrough](../docs/TUTORIAL.md) or [inspect the nine recorded runs](results/v0.1.0/README.md) without installing anything. To try one query, run `python -m experiments.run --ids f07`. FDA experiments use BM25 unless overridden by `RETRIEVAL_MODE` or `--retrieval`. See the [baseline assessment](../docs/BASELINE.md) for limitations.

## Dataset

[fda_english.jsonl](fda_english.jsonl) contains 50 unique English questions:

- `f01`–`f12`: factual questions.
- `t01`–`t08`: dates and timing.
- `w01`–`w08`: withdrawal updates, distinct from original announcement dates.
- `i01`–`i06`: multiple indications for one drug, two notices each.
- `m01`–`m06`: cross-document comparisons, two notices each.
- `u01`–`u10`: missing facts, dates outside the snapshot, current status or individual treatment requests.

Each case includes a short reference and a map of document ID to a literal anchor. An empty map is an abstention label. `python -m experiments.dataset` validates all positive anchors against the pinned snapshot and prints the cases. Neither the references nor the labels are given to the agent. This check cannot rule out alternative passages or prove the negatives. The labels are not clinically adjudicated.

## 1. Compare local retrieval

```bash
python -m experiments.run --strategy recursive --retrieval bm25 dense hybrid rerank
python -m experiments.run --strategy paragraphs --retrieval bm25 dense hybrid rerank
```

Each method receives the original question without a planner, grader or rewrite. All use the same snapshot and a final budget of four passages. Within a command, the index and models are reused lazily. `setup_seconds` measures incremental initialization, not comparable cold starts. To measure latency, run one variant per process on an idle machine and repeat.

### Worked example: the right document but the wrong passage

```bash
python -m experiments.run --strategy recursive --retrieval dense bm25 --ids f07
```

Open `rows.jsonl` in each of the two output directories. Find `retrieved[0]`, the first round. For `f07`, the expected notice is `01705d58bd2cbe5535ae4a950627fe08` and the required text is `osteoid osteoma in the extremities`.

In the recorded run, dense search put chunk 2 of that notice first but missed the anchor. Its document recall was 1 and passage recall was 0. BM25 put chunk 1 first and retrieved the anchor, so both scores were 1. This example explains why the benchmark checks more than a URL. The anchor is a scoring rule, not proof that no alternative passage could support a response.

### Observed results for the v0.1.0 baseline

FDA revision `0d830a02`, dataset SHA-256 `a9f72bb661d1b0ff6259795964ad820cf92082eaa0feaf159d3164382cf58c95`. MiniLM tokenizer, 200 tokens, recursive with 40 overlap (1,455 chunks) or paragraph packing without overlap (1,437 chunks). Both strategies produced the same aggregate retrieval quality below. Eight runs of 50 questions completed with no retrieval errors or chat calls. Recall excludes the ten negatives.

- **Dense MiniLM:** 81.25% passage Recall@4, 90% document recall, all required passages for 31/40 questions.
- **BM25:** 100% passage and document recall, all required passages for 40/40.
- **Hybrid RRF:** 97.5% passage recall, 98.75% document recall, all required passages for 38/40.
- **Hybrid plus local cross-encoder:** 100% passage and document recall, all required passages for 40/40.

For recursive splitting, mean observed query latency across 50 cases was 76.79 ms dense, 0.69 ms BM25, 73.24 ms hybrid and 385.11 ms reranked. For paragraphs it was 248.41, 0.44, 191.43 and 1,192.04 ms respectively. Runs shared CPU; timing differences do not establish that a splitter is faster.

On the 12 two-source cases with recursive splitting, dense search retrieved both anchors in 7/12, hybrid in 10/12, and BM25 and reranking in 12/12. Many questions include exact drug names, study codes and dates. BM25 is the FDA default because the additional reranker cost did not improve its score. Test paraphrases, aliases, misspellings and questions without exact entity names before generalizing. Matching a short anchor is not sufficient to establish answer correctness.

## 2. Measure the agent

This is a different experiment from raw retrieval. A generated query, a split or a rewrite can change which evidence reaches the model. The following commands reproduce the **configuration** of the small smoke test; generated answers need not be identical.

```bash
python -m experiments.run --full --strategy recursive --retrieval bm25 \
  --routing decompose --ids m01 u04 u05 --judge
```

`direct` skips the planner; `llm` allows one tool query; `decompose` allows two in a single planning turn. Separate requests do not share graph state. Hold the judge flag constant when comparing semantic metrics. `--limit N` takes the first N eligible examples in dataset order, not a random sample. Full runs accept one retrieval mode at a time and stop at the first operational error, saving completed rows. Resume by supplying the remaining IDs.

The usual verified path uses four chat calls: plan, grade, draft and verify. Direct retrieval saves one. Rewrites, repairs and the provider's structured-output fallback can add calls. `--judge` makes a separate assessment of each published answer. The judge sees the reference, context, claims and quotes but not the graph verdict. It uses the same underlying chat model and can share its biases.

### Small end-to-end check

With BM25, recursive splitting, `decompose` and Groq `openai/gpt-oss-20b`, the final three-case run produced:

- `m01`: two queries in one round, two distinct cited notices, 3.06 s before the judge. The judge scored faithfulness, citation precision, citation coverage and agreement with the reference as 1 on **one answered question**. Five assistant calls were observed; one had no usage report, so the total cost is unknown.
- `u04`: one search, then `insufficient_evidence` for an unrecorded vial lot number. No citations. Three model calls, 3.16 s.
- `u05`: `out_of_scope` for present approval status. No search, no model call, about 7 ms.

All three answer/abstain decisions matched the labels. This is a smoke test, not a 50-question answer-quality estimate or evidence that one routing policy wins.

The comparative routing study is **pending**. The eight local retrieval runs did not use the planner. The [three-case smoke test](results/v0.1.0/end_to_end/bm25-decompose/rows.jsonl) exercised `decompose` only.

## 3. Interpret the files

The [v0.1.0 archive](results/v0.1.0/README.md) is included in Git. New runs create sibling directories named `experiments/results/v0.1.0-<strategy>-<retrieval>-<run_id>/` (ignored by Git). A random UUID distinguishes repeated runs. New runs do not overwrite the archive.

- `metadata.json`: `project_version`, run ID, dataset digest, FDA revision, model settings, routing, chunking, rates and requested case count. The application version is independent of the source dataset's schema version.
- `rows.jsonl`: question, plan kind when available, executed queries, chunk IDs by round, final response, metrics and sanitized errors. `searches` counts individual queries; `retrieval_rounds` counts merged evidence sets.
- `summary.json`: per-question macro averages with the eligible `n` for each metric, overall and by category. Check denominators before comparing partial runs.

**Retrieval.** `recall_at_4` is the fraction of required document/anchor pairs found in the first four passages after whitespace normalization. One of two matches scores 0.5. `document_recall_at_4` ignores passage text. `all_evidence_at_4` requires every anchor. An anchor split across chunks does not match. Full runs record the first and final round separately (`last_recall_at_4`), never a union of retries.

**Decision.** `abstention_accuracy` measures whether the agent answered or declined as expected, not whether an answer is factually correct. Errors are not correct abstentions. Inspect `unanswerable` separately: always answering would score 80% overall.

**Semantic metrics.** Only evaluated for published answers with `--judge`. `faithfulness` is the fraction of claims entailed by the final retrieved context. `citation_precision` is the fraction of claim–citation links that contribute support. `citation_coverage` is the fraction of claims fully supported by their own cited quotes. `answers_reference` checks the answer against the reference. A correct marker or matching URL alone does not establish support. Review critical answers manually.

**Time and cost.** `latency_ms` excludes index preparation and the separate `judge_` metrics. `llm_calls` counts LangChain model starts, not internal HTTP retries. With complete usage metadata, `estimated_usd` is `(input_tokens × INPUT_USD_PER_MILLION + output_tokens × OUTPUT_USD_PER_MILLION) / 1,000,000`. Rates default to zero as a free-tier assumption, not a billing statement. If `calls_without_usage` is positive, token and cost totals are omitted. Hardware, downloads and LangSmith charges are excluded.

## 4. LangSmith

See the [step-by-step trace guide](../docs/LANGSMITH.md) to distinguish the static graph, live traces and saved experiments. Set `LANGSMITH_API_KEY` and optionally `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` and `LANGSMITH_WORKSPACE_ID`. These commands send data externally:

```bash
# Live traces, potentially including evidence and unverified drafts
python -m experiments.run --full --trace --retrieval bm25 --ids m01

# Optional external write: publish the three recorded rows and scores without repeating inference
python -m experiments.publish experiments/results/v0.1.0/end_to_end/bm25-decompose
```

The runner uses `--trace`; the interactive CLI respects `LANGSMITH_TRACING`. Publishing checks the revision and dataset digest, creates or reuses a versioned dataset, validates the selected remote labels and records an experiment. First-time creation uploads all 50 labeled examples, even when the saved run contains fewer rows. Each replay is a new experiment. Compare the saved `latency_ms` and `estimated_usd`, not replay wall time. Do not publish personal data, credentials or confidential documents.
