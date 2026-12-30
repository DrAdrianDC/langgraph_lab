"""Validate provenance in code and render verified claims without another LLM call."""

import re

from src.config import MAX_ANSWER_SENTENCES
from src.schemas import Draft, Evidence, FinalResponse, Source


def _normalize(value: str) -> str:
    return " ".join(value.split())


def attribution_error(draft: Draft, allowed: dict[int, Evidence]) -> str:
    if not 1 <= len(draft.claims) <= MAX_ANSWER_SENTENCES:
        return "Invalid number of claims."
    for claim in draft.claims:
        if not claim.text or not claim.references:
            return "Each non-empty claim needs a reference."
        if re.search(r"https?://|www\.|\[\s*\d+|[\r\n]", claim.text, re.I):
            return "Remove inline links and reference markers from claim text."
        for ref in claim.references:
            passage = allowed.get(ref.evidence_id)
            if passage is None:
                return "Reference is not in the selected evidence."
            if not ref.quote or _normalize(ref.quote) not in _normalize(passage.text):
                return "Quote must be a verbatim excerpt from the referenced text."
    return ""


def render_answer(
    draft: Draft, allowed: dict[int, Evidence], notice: str,
) -> FinalResponse:
    """Number only cited excerpts, reusing the same number for the same excerpt."""
    sources: list[Source] = []
    numbers: dict[tuple[str, str], int] = {}
    sentences = []
    for claim in draft.claims:
        markers = []
        for ref in claim.references:
            evidence = allowed[ref.evidence_id]
            quote = _normalize(ref.quote)
            key = (evidence.chunk_id, quote)
            if key not in numbers:
                metadata = evidence.model_dump(exclude={"text"})
                sources.append(Source(**metadata, quote=quote))
                numbers[key] = len(sources)
            marker = f"[{numbers[key]}]"
            if marker not in markers:
                markers.append(marker)
        sentences.append(f"{claim.text} {''.join(markers)}")
    return FinalResponse(
        status="answered", answer=" ".join(sentences), sources=sources, notice=notice,
    )
