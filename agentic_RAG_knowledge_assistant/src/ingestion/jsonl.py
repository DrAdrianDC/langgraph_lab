"""Generic JSONL ingestion adapter.

Use this when a corpus is already prepared as one JSON object per line.
The agent graph does not need to change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document

from src.config import INGESTION_PATH

_CONTENT_KEYS = ("content", "page_content", "text")


class JsonlSource:
    """Load documents from a local JSONL file."""

    name = "jsonl"

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or INGESTION_PATH)

    def load(self) -> list[Document]:
        if not self.path.exists():
            raise FileNotFoundError(f"JSONL source not found: {self.path}")

        documents: list[Document] = []
        ids: set[str] = set()
        with self.path.open(encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected JSON object on line {line_number}.")
                content = _extract_content(record)
                if not content:
                    raise ValueError(
                        f"JSONL record on line {line_number} has no content field."
                    )
                metadata = {
                    key: value
                    for key, value in record.items()
                    if key not in _CONTENT_KEYS
                }
                metadata["source"] = metadata.get("source") or self.path.name
                identity = next(
                    (str(record[key]).strip() for key in ("doc_id", "rag_id", "id")
                     if record.get(key) is not None and str(record[key]).strip()),
                    None,
                )
                if not identity:
                    digest = hashlib.sha256(line.encode()).hexdigest()[:16]
                    identity = f"{self.path.name}:{line_number}:{digest}"
                if identity in ids:
                    raise ValueError(f"Duplicate document ID on line {line_number}.")
                ids.add(identity)
                metadata["doc_id"] = identity
                documents.append(Document(page_content=content, metadata=metadata))
        return documents


def _extract_content(record: dict) -> str:
    for key in _CONTENT_KEYS:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""
