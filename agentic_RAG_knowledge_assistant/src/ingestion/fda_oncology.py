"""Read the published oncology notifications, never the repository HTML or raw scrape."""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import requests
from langchain_core.documents import Document

from src.ingestion.jsonl import JsonlSource

REVISION = "0d830a026df6705fd3e3ae1a15924a027d15acda"
SNAPSHOT_URL = (
    f"https://raw.githubusercontent.com/DrAdrianDC/document_AI_pipelines/{REVISION}/"
    "fda_oncology/Output/fda_oncology.jsonl"
)
SHA256 = "b559cd1ed553c3e1e32a5498a806d7d64f4423632da2befd0f1f9832480c8122"
CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / f"oncology-{REVISION}.jsonl"

# High-confidence exclusions complement, not replace, semantic scope checks.
_CURRENT = re.compile(
    r"\b(today|now|current(?:ly)?|still approved|"
    r"is (?:[\w-]+ ){1,5}approved|as of today)\b", re.I,
)
_PERSONAL = re.compile(
    r"\b(should i (?:take|use|receive)|my dose|for my patient)\b", re.I,
)


def _ensure_snapshot(path: Path) -> None:
    if path.exists():
        payload = path.read_bytes()
    else:
        response = requests.get(SNAPSHOT_URL, timeout=30)
        response.raise_for_status()
        payload = response.content
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError(f"Corpus does not match the pinned snapshot: {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)


class FdaOncologySource(JsonlSource):
    name = "fda_oncology"
    policy = (
        "This is a historical snapshot of US FDA oncology notifications in English, "
        "not a live approval registry or prescribing information. Rewrite searches in "
        "English, preserving drug names, indication and time. Answer only as historical "
        "events, with dates. Metadata date is the original notification, not the withdrawal "
        "date. 'active' does not establish current validity. For withdrawn "
        "records explicitly mention withdrawal of that specific indication in the answer; "
        "never extend withdrawal to the whole drug. Decline present-day status, "
        "individual treatment advice and exhaustive counts based on a sample."
    )

    @staticmethod
    def scope_error(question: str) -> str:
        if _PERSONAL.search(question):
            return "I cannot recommend individual treatments based on these notices."
        if _CURRENT.search(question):
            return ("I cannot confirm current approval status from this historical snapshot. "
                    "Check the latest FDA record for this indication.")
        return ""

    def __init__(self, path: str | Path | None = None) -> None:
        override = path or os.getenv("FDA_ONCOLOGY_PATH")
        self.pinned = not override
        super().__init__(override or CACHE)
        self.notice = (
            "Historical FDA notices " + ("(2020–2025)" if self.pinned else "(local copy)")
            + ". They do not establish current approval status or replace medical advice."
        )

    def load(self) -> list[Document]:
        if self.pinned:
            _ensure_snapshot(self.path)
        documents = super().load()
        if not documents:
            raise ValueError("Empty FDA corpus.")
        for doc in documents:
            m = doc.metadata
            required = ("title", "url", "date", "rag_id", "status", "version")
            if not all(isinstance(m.get(k), str) and m[k].strip() for k in required):
                raise ValueError("Incomplete FDA metadata.")
            url = urlsplit(m["url"])
            if (
                m["source"] != self.name or m["version"] != "2.1"
                or m["doc_id"] != m["rag_id"] or m["status"] not in ("active", "withdrawn")
                or url.scheme != "https" or url.hostname not in ("www.fda.gov", "fda.gov")
                or not url.path.strip("/")
            ):
                raise ValueError(f"Invalid FDA record: {m['doc_id']}")
            m["date"] = datetime.strptime(m["date"], "%m/%d/%Y").date().isoformat()
            if m["status"] == "withdrawn":
                m["warning"] = "WITHDRAWN for the indication in this notice"
        return documents
