# FDA Oncology · v0.1.0 results

These nine runs use the [English benchmark](../../fda_english.jsonl) and the same pinned FDA snapshot. Open a method folder to inspect `metadata.json` (configuration), `rows.jsonl` (one observation per question) and `summary.json` (macro averages with sample sizes).

## Retrieval only

Each link opens a complete 50-question run. Retrieval uses the original question without a planner or chat model. Passage Recall@4 averages the fraction of required document/anchor pairs found for each of the 40 answerable questions. The ten negatives have no required passage.

- **BM25:** [recursive](retrieval/recursive/bm25/) · [paragraphs](retrieval/paragraphs/bm25/). Recall 100%; complete evidence 40/40.
- **Dense MiniLM:** [recursive](retrieval/recursive/dense/) · [paragraphs](retrieval/paragraphs/dense/). Recall 81.25%; complete evidence 31/40.
- **Hybrid RRF:** [recursive](retrieval/recursive/hybrid/) · [paragraphs](retrieval/paragraphs/hybrid/). Recall 97.5%; complete evidence 38/40.
- **Hybrid plus cross-encoder:** [recursive](retrieval/recursive/rerank/) · [paragraphs](retrieval/paragraphs/rerank/). Recall 100%; complete evidence 40/40.

Both chunkers produced the same aggregate recall. We chose BM25 for FDA because it matched the highest measured recall without embeddings or a cross-encoder. This is evidence for this dataset, not for arbitrary corpora. Keep all four rankings to inspect misses and reproduce the selection.

## End-to-end check

The [three responses](end_to_end/bm25-decompose/rows.jsonl) use BM25, recursive chunking, the `decompose` planner and Groq. `m01` returned two citations, `u04` declined a missing fact and `u05` declined a request for current approval status. See [configuration](end_to_end/bm25-decompose/metadata.json) and [metrics](end_to_end/bm25-decompose/summary.json). Only `m01` was eligible for semantic judging. Its cost is unknown because one model call lacked usage data.

## Provenance and verification

These are recorded observations, not regenerated model outputs. The archive keeps the original rows, timings and summaries. Archive metadata adds `archive_version` and uses the SHA-256 of each `rows.jsonl` as its stable `run_id`. The FDA `revision` and `dataset_sha256` identify the inputs separately. New runs use UUIDs and stay outside this release directory.

From the project root:

```bash
python -m pytest -q tests/test_experiments.py -k release_archive
RUN_FDA_RETRIEVAL=1 python -m pytest -q tests/test_experiments.py -k release_recall
```

The first check validates the nine runs, question identities, content digests, response schemas and recalculated summaries. The second rebuilds both chunk sets, recomputes retrieval metrics from all 400 saved rankings and reruns BM25 on both strategies. It needs the snapshot and tokenizer, not Groq or LangSmith. To recompute every ranking from scratch, follow the [experiment instructions](../../README.md#1-compare-local-retrieval).
