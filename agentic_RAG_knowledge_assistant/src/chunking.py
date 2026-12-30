"""Split loaded documents into retrieval chunks.

This module is independent of the ingestion source. Swap the splitter here
without changing loaders or the agent graph.
"""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256

from langchain_core.documents import Document

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY, ENCODER_WINDOW, TOKENIZER_MODEL

STRATEGIES = ("recursive", "paragraphs")


def pack_paragraphs(
    text: str, count: Callable[[str], int], limit: int, split_long: Callable[[str], list[str]],
) -> list[str]:
    """Pack intact adjacent paragraphs without overlap or invented source text."""
    parts = []
    current = ""
    for line in text.splitlines(keepends=True):
        if current and count(current + line) > limit:
            parts.append(current.strip())
            current = ""
        if count(line) > limit:
            parts.extend(split_long(line))
        else:
            current += line
    return [part for part in [*parts, current.strip()] if part]


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    strategy: str = CHUNK_STRATEGY,
) -> list[Document]:
    """Split documents with a recursive splitter sized by the embedding tokenizer."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown CHUNK_STRATEGY: {strategy}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    # Whole documents may exceed the encoder window during length measurement.
    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))

    text_splitter = RecursiveCharacterTextSplitter(
        length_function=count_tokens,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap if strategy == "recursive" else 0,
        keep_separator="start" if strategy == "recursive" else "end",
        separators=["\n\n", "\n", " ", ""] if strategy == "recursive" else [". ", "; ", " ", ""],
    )
    special_tokens = tokenizer.num_special_tokens_to_add()
    chunks = []
    for doc in documents:
        parent = doc.metadata["doc_id"]
        segments = (
            text_splitter.split_text(doc.page_content) if strategy == "recursive"
            else pack_paragraphs(doc.page_content, count_tokens, chunk_size, text_splitter.split_text)
        )
        for index, text in enumerate(segments, 1):
            chunk = Document(page_content=text, metadata=dict(doc.metadata))
            if ENCODER_WINDOW and count_tokens(chunk.page_content) + special_tokens > ENCODER_WINDOW:
                raise ValueError("Chunk exceeds the encoder window. Reduce CHUNK_SIZE.")
            digest = sha256(chunk.page_content.encode()).hexdigest()[:12]
            chunk.metadata["chunk_id"] = f"{parent}:{index}:{digest}"
            chunks.append(chunk)
    return chunks
