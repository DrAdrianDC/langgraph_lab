"""Environment variables, model names, chunking, retrieval, and ingestion selection."""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

DEFAULT_SOURCE_URLS: tuple[str, ...] = (
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
    "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
)

# Groq hosts the chat model. Embeddings run locally because Groq has no embeddings API.
LLM_MODEL: str = os.getenv("LLM_MODEL", "groq:openai/gpt-oss-20b")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
TOKENIZER_MODEL = os.getenv("TOKENIZER_MODEL", EMBEDDING_MODEL)
ENCODER_WINDOW = int(os.getenv(
    "ENCODER_WINDOW", "256" if EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2" else "0",
))
# MiniLM truncates above 256 tokens, so chunks stay below that window.
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "200"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "40"))
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "recursive")
RETRIEVER_K: int = int(os.getenv("RETRIEVER_K", "4"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "12"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-2-v2")
ROUTING_MODE = os.getenv("ROUTING_MODE", "decompose")
MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))
MAX_REPAIRS = int(os.getenv("MAX_REPAIRS", "1"))
MAX_ANSWER_SENTENCES: int = int(os.getenv("MAX_ANSWER_SENTENCES", "3"))


def _parse_source_urls(raw_value: str | None) -> list[str]:
    """Return configured source URLs, falling back to the LangGraph tutorial posts."""
    if not raw_value or not raw_value.strip():
        return list(DEFAULT_SOURCE_URLS)
    return [url.strip() for url in raw_value.split(",") if url.strip()]


SOURCE_URLS: list[str] = _parse_source_urls(os.getenv("SOURCE_URLS"))
INGESTION_SOURCE: str = os.getenv("INGESTION_SOURCE", "fda_oncology").strip().lower()
INGESTION_PATH: str = os.getenv("INGESTION_PATH", "data/corpus.jsonl")


def retrieval_mode_for(source_name: str) -> str:
    """Use the measured lexical baseline only for FDA, unless explicitly overridden."""
    return os.getenv("RETRIEVAL_MODE", "bm25" if source_name == "fda_oncology" else "dense")


@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    """Construct the selected provider only when the CLI needs it."""
    if LLM_MODEL.startswith("groq:") and not os.getenv("GROQ_API_KEY"):
        raise ValueError("Set GROQ_API_KEY in .env before using Groq.")
    return init_chat_model(LLM_MODEL, temperature=LLM_TEMPERATURE)


def invoke_structured(model: BaseChatModel, schema: type, messages: list[tuple[str, str]]):
    """Retry a Groq JSON generation failure once using the same schema as a tool."""
    if getattr(model, "model_name", None) in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        from groq import BadRequestError

        try:
            return model.with_structured_output(
                schema, method="json_schema", strict=True, reasoning_effort="low",
            ).invoke(messages)
        except BadRequestError as exc:
            body = exc.body if isinstance(exc.body, dict) else {}
            error = body.get("error", body)
            if not isinstance(error, dict) or error.get("code") != "json_validate_failed":
                raise
    return model.with_structured_output(schema).invoke(messages)


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Build and cache the free local embedding model used for indexing and search."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
