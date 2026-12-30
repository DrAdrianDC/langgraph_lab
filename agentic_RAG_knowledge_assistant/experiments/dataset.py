"""English FDA questions with gold document IDs and literal evidence anchors."""

import json
from pathlib import Path

from src.ingestion.fda_oncology import REVISION, FdaOncologySource

DATASET = Path(__file__).with_name("fda_english.jsonl")


def cases() -> list[dict]:
    rows = []
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows.append({**row, "abstain": row["category"] == "unanswerable"})
    if len(rows) != 50 or any(len({row[k] for row in rows}) != 50 for k in ("id", "question")):
        raise ValueError("Expected 50 unique English questions and IDs.")
    return rows


def validate(source: FdaOncologySource) -> None:
    if not source.pinned:
        raise ValueError(f"Unset FDA_ONCOLOGY_PATH to run the benchmark on {REVISION}.")
    texts = {doc.metadata["doc_id"]: doc.page_content for doc in source.load()}
    for row in cases():
        if row["abstain"] == bool(row["evidence"]):
            raise ValueError(f"Inconsistent label: {row['id']}")
        for doc_id, anchor in row["evidence"].items():
            if not anchor.strip() or anchor not in texts.get(doc_id, ""):
                raise ValueError(f"Missing reference span: {row['id']} / {doc_id}")


if __name__ == "__main__":
    validate(FdaOncologySource())
    for case in cases():
        print(json.dumps(case, ensure_ascii=False))
