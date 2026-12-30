"""Swappable ingestion adapters for the agentic RAG template."""

from src.ingestion.base import IngestionSource
from src.ingestion.fda_oncology import FdaOncologySource
from src.ingestion.jsonl import JsonlSource
from src.ingestion.registry import (
    available_sources,
    get_source,
    load_documents,
    register_source,
)
from src.ingestion.web import WebPagesSource, load_web_page

__all__ = [
    "FdaOncologySource",
    "IngestionSource",
    "JsonlSource",
    "WebPagesSource",
    "available_sources",
    "get_source",
    "load_documents",
    "load_web_page",
    "register_source",
]
