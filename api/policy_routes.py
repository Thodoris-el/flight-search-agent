"""FastAPI endpoint for hybrid airline policy retrieval."""

from dataclasses import asdict

from fastapi import APIRouter, HTTPException, status
from psycopg import InterfaceError, OperationalError

from api.policy_schemas import PolicyChunkOutput, PolicySearchRequest, PolicySearchResponse
from api.schemas import APIError
from scripts.observability import event
from services.policy_rag import search_policy_chunks as find_policy_chunks


router = APIRouter(prefix="/policies", tags=["Policies"])


@router.post(
    "/search",
    operation_id="search_airline_policies",
    summary="Search airline policy chunks with hybrid BM25/HNSW retrieval and optional reranking",
    description=(
        "Retrieves matching airline policy chunks using full-corpus BM25 and filtered pgvector HNSW "
        "fused via reciprocal rank fusion (RRF), with optional CrossEncoder reranking when "
        "POLICY_RERANK_ENABLED=true. Optionally filter by IATA airline_code."
    ),
    response_model=PolicySearchResponse,
    responses={
        503: {
            "model": APIError,
            "description": "The policy database is unavailable.",
        },
    },
)
def search_airline_policies(criteria: PolicySearchRequest) -> PolicySearchResponse:
    """Run synchronous DB/embedding/reranking work in FastAPI's worker thread pool."""
    try:
        event("policy.search.criteria", criteria=criteria.model_dump(mode="json"))
        matches = find_policy_chunks(
            criteria.query,
            airline_code=criteria.airline_code,
            top_k=criteria.top_k,
        )
        result = PolicySearchResponse(
            chunks=[PolicyChunkOutput(**asdict(match)) for match in matches]
        )
        event(
            "policy.search.results",
            count=len(result.chunks),
            airline_code=criteria.airline_code,
            citations=[f"[{c.airline_code}:{c.section_heading}]" for c in result.chunks],
        )
        return result
    except (OperationalError, InterfaceError) as error:
        event("policy.search.database_unavailable", error_type=type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Flight database is unavailable.",
        ) from error
