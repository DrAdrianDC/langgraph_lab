"""Register and resolve ingestion adapters by name."""

from __future__ import annotations

from langchain_core.documents import Document

from src.config import INGESTION_SOURCE
from src.ingestion.base import IngestionSource
from src.ingestion.fda_oncology import FdaOncologySource
from src.ingestion.jsonl import JsonlSource
from src.ingestion.web import WebPagesSource

_SOURCES: dict[str, type[IngestionSource]] = {
    FdaOncologySource.name: FdaOncologySource,
    WebPagesSource.name: WebPagesSource,
    JsonlSource.name: JsonlSource,
}


def register_source(source_cls: type[IngestionSource]) -> None:
    """Add or replace an ingestion adapter without changing the agent graph."""
    _SOURCES[source_cls.name] = source_cls


def available_sources() -> list[str]:
    """Return the registered ingestion adapter names."""
    return sorted(_SOURCES)


def get_source(name: str | None = None) -> IngestionSource:
    """Build the configured ingestion adapter."""
    source_name = name or INGESTION_SOURCE
    try:
        source_cls = _SOURCES[source_name]
    except KeyError as exc:
        known = ", ".join(available_sources())
        raise ValueError(
            f"Unknown ingestion source '{source_name}'. Available: {known}"
        ) from exc
    return source_cls()


def load_documents(name: str | None = None) -> list[Document]:
    """Load documents from the selected ingestion adapter."""
    return get_source(name).load()
