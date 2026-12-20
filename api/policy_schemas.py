"""Pydantic v2 request and response contracts for airline policy RAG search."""

from typing import Annotated

from pydantic import Field, StringConstraints, field_validator

from api.schemas import APIModel


class PolicySearchRequest(APIModel):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ] = Field(
        description="Natural-language question about airline policies.",
        examples=["What is Aegean's Economy cabin baggage weight limit?"],
    )
    airline_code: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{2,3}$")] | None = Field(
        default=None,
        description="Optional two- or three-character IATA airline code filter (e.g., A3, BA, LH).",
        examples=["A3", "LH"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        strict=True,
        description="Maximum number of policy chunks to return (1-20).",
    )

    @field_validator("airline_code", mode="before")
    @classmethod
    def normalize_airline_code(cls, value):
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip().upper()
        return value


class PolicyChunkOutput(APIModel):
    chunk_id: int = Field(gt=0)
    airline_code: Annotated[str, StringConstraints(pattern=r"^[A-Z0-9]{2,3}$")]
    section_heading: str
    source_path: str
    content: str
    rrf_score: float = Field(gt=0, allow_inf_nan=False)
    rerank_score: float | None = Field(default=None, allow_inf_nan=False)
    bm25_rank: int | None = Field(default=None, ge=1)
    hnsw_rank: int | None = Field(default=None, ge=1)


class PolicySearchResponse(APIModel):
    chunks: list[PolicyChunkOutput] = Field(
        description="Policy chunks ordered by rerank score (when enabled) or RRF score descending.",
    )
