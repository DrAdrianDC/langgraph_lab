"""Provider-independent contracts. Only the application creates public sources."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Provenance(BaseModel):
    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    title: str = ""
    url: str = ""
    date: str = ""
    status: str = ""
    warning: str = ""


class Evidence(Provenance):
    text: str = Field(min_length=1)


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class Grade(ModelOutput):
    decision: Literal["adequate", "insufficient", "out_of_scope"]
    useful_ids: list[int]
    feedback: str


class Rewrite(ModelOutput):
    query: str


class Reference(ModelOutput):
    evidence_id: int
    quote: str


class Claim(ModelOutput):
    text: str
    references: list[Reference]


class Draft(ModelOutput):
    claims: list[Claim]


class ClaimCheck(ModelOutput):
    claim_number: int
    supported: bool
    correctly_attributed: bool


class Verification(ModelOutput):
    checks: list[ClaimCheck]
    complete: bool
    missing_evidence: bool
    conflict_or_policy_violation: bool
    feedback: str


class Source(Provenance):
    quote: str = Field(min_length=1)


class FinalResponse(BaseModel):
    status: Literal["answered", "direct", "insufficient_evidence", "out_of_scope", "error"]
    language: Literal["en"] = "en"
    answer: str = Field(min_length=1)
    sources: list[Source] = Field(default_factory=list)
    notice: str = ""

    @model_validator(mode="after")
    def consistent_citations(self):
        if (self.status == "answered") != bool(self.sources):
            raise ValueError("Only answered responses must have sources.")
        markers = set(re.findall(r"\[(\d+)\]", self.answer))
        if markers != {str(i) for i in range(1, len(self.sources) + 1)}:
            raise ValueError("Citation markers must match the provided sources.")
        return self
