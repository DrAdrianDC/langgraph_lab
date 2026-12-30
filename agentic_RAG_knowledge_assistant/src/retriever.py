"""A reusable index and selectable retrieval policies with one evidence contract."""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

from langchain_core.documents import Document

from src.chunking import split_documents
from src.config import CANDIDATE_K, CHUNK_STRATEGY, RERANK_MODEL, RETRIEVER_K, get_embeddings
from src.ingestion import IngestionSource
from src.ranking import BM25, fuse, rerank
from src.schemas import Evidence

Search = Callable[[str], list[Evidence]]
MODES = ("dense", "bm25", "hybrid", "rerank")


def to_evidence(doc: Document) -> Evidence:
    """Allowlist fields; never pass arbitrary JSONL metadata to the chat provider."""
    metadata = doc.metadata
    return Evidence(
        text=doc.page_content,
        doc_id=metadata["doc_id"],
        chunk_id=metadata["chunk_id"],
        source=metadata["source"],
        **{key: metadata.get(key) or "" for key in ("title", "url", "date", "status", "warning")},
    )


class SearchIndex:
    def __init__(self, source: IngestionSource, strategy: str = CHUNK_STRATEGY):
        self.source = source
        self.strategy = strategy

    @cached_property
    def chunks(self) -> list[Document]:
        chunks = split_documents(self.source.load(), strategy=self.strategy)
        if not chunks:
            raise ValueError("No indexable chunks in this corpus.")
        return chunks

    @cached_property
    def store(self):
        from langchain_core.vectorstores import InMemoryVectorStore

        return InMemoryVectorStore.from_documents(self.chunks, get_embeddings())

    @cached_property
    def lexical(self) -> BM25:
        return BM25([to_evidence(doc) for doc in self.chunks])

    @cached_property
    def cross_encoder(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(RERANK_MODEL, device="cpu")


class DocumentSearch:
    def __init__(self, index: SearchIndex, mode: str, k: int = RETRIEVER_K):
        if mode not in MODES or k < 1:
            raise ValueError(f"Expected a retrieval mode in {MODES} and a positive k.")
        self.index = index
        self.source = index.source
        self.mode = mode
        self.k = k

    def prepare(self) -> None:
        """Warm only the models needed by this run; CLI queries initialize lazily."""
        if self.mode != "bm25":
            _ = self.index.store
        if self.mode != "dense":
            _ = self.index.lexical
        if self.mode == "rerank":
            _ = self.index.cross_encoder

    def __call__(self, query: str) -> list[Evidence]:
        if self.mode == "bm25":
            return self.index.lexical.search(query, self.k)
        pool = self.k if self.mode == "dense" else max(self.k, CANDIDATE_K)
        dense = [to_evidence(d) for d in self.index.store.similarity_search(query, k=pool)]
        if self.mode == "dense":
            return dense
        candidates = fuse([dense, self.index.lexical.search(query, pool)], pool)
        if self.mode == "rerank":
            return rerank(self.index.cross_encoder, query, candidates, self.k)
        return candidates[:self.k]


class DenseSearch(DocumentSearch):
    """Convenience constructor for the original dense-only baseline."""

    def __init__(self, source: IngestionSource, *, strategy: str = CHUNK_STRATEGY, k: int = RETRIEVER_K):
        super().__init__(SearchIndex(source, strategy), "dense", k)
