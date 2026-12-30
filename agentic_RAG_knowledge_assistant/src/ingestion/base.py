"""Contract that every ingestion adapter must satisfy."""

from __future__ import annotations

from typing import Protocol

from langchain_core.documents import Document


class IngestionSource(Protocol):
    """Load raw documents from one knowledge source.

    Adapters supply unique doc_id and displayable source metadata. Optional
    title, url, date, status and warning travel with each chunk. A trusted
    adapter may define a corpus-wide policy and a user-facing notice; these
    are never read from individual untrusted records.
    """

    name: str

    def load(self) -> list[Document]:
        """Return documents with page_content and metadata."""
