"""Run local retrieval by default. Explicit flags enable Groq, judging and tracing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from langchain_core.runnables import RunnableLambda
from langsmith import tracing_context

from experiments.dataset import DATASET, cases, validate
from experiments.metrics import Usage, decision_metrics, judge, retrieval_metrics, summarize
from src import __version__, config
from src.chunking import STRATEGIES
from src.ingestion.fda_oncology import REVISION, FdaOncologySource
from src.retriever import MODES, DocumentSearch, SearchIndex
from src.routing import ROUTING_MODES

RESULTS = Path(__file__).with_name("results")
VERSION = f"v{__version__}"


def measure(case, search, graph, *, use_judge=False, rates=(0.0, 0.0)):
    question = case["question"]
    row = {k: case[k] for k in ("id", "category", "question")}
    rounds, usage, final = [], Usage(), None
    scores = {}
    queries = []
    started = perf_counter()
    try:
        if graph is None:
            rounds.append(search(question))
            queries.append(question)
        else:
            # Never pass gold labels to the graph. Collect IDs at each actual retrieval.
            for update in graph.stream(
                {"question": question}, stream_mode="updates",
                config={"callbacks": [usage], "metadata": {"case_id": case["id"], "project_version": VERSION}},
            ):
                for change in update.values():
                    if "plan_kind" in change:
                        row["plan_kind"] = change["plan_kind"]
                    if "evidence" in change:
                        queries.extend(change["executed_queries"])
                        rounds.append(list(change["evidence"].values()))
                    if "final" in change:
                        final = change["final"]
            if final is None:
                raise RuntimeError("No final response")
    except Exception as exc:
        row["error"] = type(exc).__name__  # no provider exception body or draft
        if graph is not None:
            scores["abstention_accuracy"] = 0
    scores["latency_ms"] = round((perf_counter() - started) * 1000, 3)
    scores["error_rate"] = int("error" in row)
    scores.update(usage.scores(*rates))
    scores["searches"] = len(queries)
    scores["retrieval_rounds"] = len(rounds)
    row["queries"] = queries
    row["retrieved"] = [[hit.chunk_id for hit in hits] for hits in rounds]
    if rounds or "error" not in row:
        scores.update(retrieval_metrics(case["evidence"], rounds[0] if rounds else []))
        if graph is not None:
            last = retrieval_metrics(case["evidence"], rounds[-1] if rounds else [])
            if last:
                scores["last_recall_at_4"] = last["recall_at_4"]
    if final:
        row["response"] = final.model_dump()
        scores.update(decision_metrics(case, final))
        if use_judge and final.status == "answered":
            audit_usage = Usage()
            start = perf_counter()
            try:
                # Separate callback context: audit cost does not inflate assistant usage.
                audit = RunnableLambda(lambda _: judge(case, final, rounds[-1]))
                scores.update(audit.invoke({}, config={"callbacks": [audit_usage]}))
            except Exception as exc:
                row["judge_error"] = type(exc).__name__
            scores["judge_latency_ms"] = round((perf_counter() - start) * 1000, 3)
            scores.update({f"judge_{k}": v for k, v in audit_usage.scores(*rates).items()})
    return {**row, "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default=config.CHUNK_STRATEGY)
    parser.add_argument("--retrieval", nargs="+", choices=MODES,
                        default=[config.retrieval_mode_for(FdaOncologySource.name)])
    parser.add_argument("--routing", choices=ROUTING_MODES, default=None)
    parser.add_argument("--full", action="store_true", help="Run the assistant, including LLM calls.")
    parser.add_argument("--judge", action="store_true", help="Extra semantic audit of published answers.")
    parser.add_argument("--trace", action="store_true", help="Send full graph traces to LangSmith.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--ids", nargs="+", help="Example IDs, e.g. w01 m01")
    args = parser.parse_args()
    if (args.judge or args.trace or args.routing) and not args.full:
        parser.error("--judge, --trace and --routing require --full")
    if args.full and len(args.retrieval) != 1:
        parser.error("Choose one retrieval mode per --full run to control provider usage.")
    selected = [c for c in cases() if not args.ids or c["id"] in args.ids]
    if not 1 <= args.limit <= 50 or (args.ids and len(selected) != len(args.ids)):
        parser.error("Use unique valid IDs and a limit of 1–50.")
    selected = selected[:args.limit]
    rates = (float(os.getenv("INPUT_USD_PER_MILLION", "0")), float(os.getenv("OUTPUT_USD_PER_MILLION", "0")))
    if args.full:
        config.get_chat_model()  # fail early on missing credentials
    source = FdaOncologySource()
    validate(source)
    index = SearchIndex(source, strategy=args.strategy)
    for mode in dict.fromkeys(args.retrieval):
        search = DocumentSearch(index, mode, k=4)
        if run_variant(search, selected, args, rates):
            return 1
    return 0


def run_variant(search, selected, args, rates):
    run_id = uuid4().hex
    path = RESULTS / f"{VERSION}-{args.strategy}-{search.mode}-{run_id}"
    path.mkdir(parents=True)
    rows = []
    with tracing_context(enabled=args.trace, project_name=os.getenv("LANGSMITH_PROJECT", "fda-oncology")):
        start = perf_counter()
        search.prepare()
        routing = (args.routing or config.ROUTING_MODE) if args.full else None
        metadata = {
            "project_version": VERSION,
            "revision": REVISION, "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "retrieval": search.mode, "routing": routing,
            "max_retries": config.MAX_RETRIES if args.full else None,
            "max_repairs": config.MAX_REPAIRS if args.full else None,
            "temperature": config.LLM_TEMPERATURE if args.full else None,
            "max_answer_sentences": config.MAX_ANSWER_SENTENCES if args.full else None,
            "candidate_k": max(4, config.CANDIDATE_K) if search.mode in ("hybrid", "rerank") else 4,
            "reranker": config.RERANK_MODEL if search.mode == "rerank" else None,
            "strategy": args.strategy, "chunk_size": config.CHUNK_SIZE,
            "overlap": config.CHUNK_OVERLAP if args.strategy == "recursive" else 0,
            "chunks": len(search.index.chunks), "setup_seconds": round(perf_counter() - start, 3),
            "embedding": config.EMBEDDING_MODEL if search.mode != "bm25" else None,
            "tokenizer": config.TOKENIZER_MODEL,
            "model": config.LLM_MODEL if args.full else None, "judge": args.judge,
            "input_usd_per_million": rates[0], "output_usd_per_million": rates[1],
            "k": 4, "requested": len(selected), "run_id": run_id,
        }
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        graph = None
        if args.full:
            from src.graph import graph_for
            graph = graph_for(search, routing=routing)
        with (path / "rows.jsonl").open("w", encoding="utf-8") as stream:
            for case in selected:
                row = measure(case, search, graph, use_judge=args.judge, rates=rates)
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                if row.get("error") or row.get("judge_error"):
                    print(f"Stopped at {case['id']}: {row.get('error') or row.get('judge_error')}")
                    break
    summary = summarize(rows)
    (path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(path, json.dumps(summary["all"], indent=2), sep="\n")
    return int(any("error" in r or "judge_error" in r for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
