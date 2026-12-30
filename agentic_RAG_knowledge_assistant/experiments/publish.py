"""Explicitly publish a saved run to LangSmith without re-running retrieval or Groq."""

import argparse
import hashlib
import json
from pathlib import Path

from langsmith import Client
from langsmith.evaluation import evaluate

from experiments.dataset import DATASET, REVISION, cases


def score_saved(outputs: dict) -> dict:
    return {"results": [{"key": k, "score": v} for k, v in outputs["scores"].items()]}


def publish(folder: Path, client: Client):
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if metadata["dataset_sha256"] != digest or metadata["revision"] != REVISION:
        raise ValueError("The local questions or FDA snapshot differ from the recorded run.")
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {row["id"]: row for row in rows}
    gold = {case["id"]: case for case in cases()}
    if not rows or len(by_id) != len(rows) or any(
        row["question"] != gold[row["id"]]["question"] for row in rows
    ):
        raise ValueError("Invalid, empty or mismatched results.")
    name = f"fda-oncology-{REVISION[:8]}-{digest[:10]}"
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(dataset_name=name, description="FDA Oncology: 50 English questions")
        client.create_examples(dataset_id=dataset.id, examples=[{
            "inputs": {"id": case["id"], "question": case["question"]},
            "outputs": {key: case[key] for key in ("reference", "evidence", "abstain")},
            "metadata": {"language": "en", "category": case["category"]},
        } for case in gold.values()])
    examples = [example for example in client.list_examples(dataset_name=name)
                if example.inputs["id"] in by_id]
    if len(examples) != len(rows) or {ex.inputs["id"] for ex in examples} != set(by_id):
        raise ValueError("Remote dataset is incomplete or has duplicate IDs.")
    for example in examples:
        case = gold[example.inputs["id"]]
        if example.inputs["question"] != case["question"] or any(
            example.outputs[key] != case[key] for key in ("evidence", "reference", "abstain")
        ):
            raise ValueError("Remote example was modified; refusing to mix labels.")

    def replay(inputs: dict) -> dict:
        return by_id[inputs["id"]]

    return evaluate(
        replay, data=examples, evaluators=[score_saved], client=client, max_concurrency=0,
        experiment_prefix=(f"fda-{metadata['strategy']}-{metadata['retrieval']}-"
                           f"{metadata['routing'] or 'raw'}-replay"),
        metadata={**metadata, "replay": True},
        description="Saved results. Use latency_ms and estimated_usd, not replay wall time.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    publish(parser.parse_args().folder, Client())
