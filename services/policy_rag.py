"""Hybrid BM25 + HNSW + RRF policy retrieval with optional CrossEncoder reranking."""

from dataclasses import dataclass
from functools import lru_cache
import logging
import math
import os
import re
from typing import Any, Sequence

from psycopg.rows import dict_row

from scripts.db import get_connection
from scripts.observability import event
from services.bm25 import rank_bm25_items
from services.embeddings import embed_destination_query
from services.hnsw import run_hnsw_query_with_fallback, validate_query_vector
from services.rrf import fuse_ranked_lists


POLICY_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
_AIRLINE_CODE_RE = re.compile(r"^[A-Z0-9]{2,3}$")


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        event("policy.config.invalid_int", level=logging.WARNING, env_var=name, value=raw, default=default)
        return default


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        event("policy.config.invalid_float", level=logging.WARNING, env_var=name, value=raw, default=default)
        return default
    if not math.isfinite(value):
        event("policy.config.nonfinite_float", level=logging.WARNING, env_var=name, value=raw, default=default)
        return default
    return value


def is_rerank_enabled() -> bool:
    return _parse_bool_env("POLICY_RERANK_ENABLED", False)


def get_rerank_candidate_pool() -> int:
    return max(1, _parse_int_env("POLICY_RERANK_CANDIDATES", 15))


def get_min_rerank_score() -> float:
    return _parse_float_env("POLICY_MIN_RERANK_SCORE", -2.0)


def get_min_rrf_score() -> float:
    # With k=60, dual-source hits score >= 2/80 = 0.025 and single-source ranks 1-2
    # score 1/61 (~0.01639) and 1/62 (~0.01613), while single-source rank 3+ scores
    # <= 1/63 (~0.01587) and is filtered out unless the other retriever agrees.
    return _parse_float_env("POLICY_MIN_RRF_SCORE", 0.016)


def get_min_hnsw_similarity() -> float:
    return _parse_float_env("POLICY_MIN_HNSW_SIMILARITY", 0.25)


@lru_cache(maxsize=1)
def get_reranker_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(POLICY_RERANK_MODEL)


@dataclass(frozen=True)
class PolicyChunkDocument:
    chunk_id: int
    airline_code: str
    section_heading: str
    source_path: str
    content: str


@dataclass(frozen=True)
class PolicyBM25Match:
    chunk_id: int
    airline_code: str
    section_heading: str
    source_path: str
    content: str
    score: float


@dataclass(frozen=True)
class PolicyHNSWMatch:
    chunk_id: int
    airline_code: str
    section_heading: str
    source_path: str
    content: str
    distance: float

    @property
    def score(self) -> float:
        return 1.0 - self.distance


@dataclass(frozen=True)
class PolicyChunkMatch:
    chunk_id: int
    airline_code: str
    section_heading: str
    source_path: str
    content: str
    rrf_score: float
    rerank_score: float | None
    bm25_rank: int | None
    hnsw_rank: int | None


def _normalize_airline_code(airline_code: str | None) -> str | None:
    if airline_code is None:
        return None
    normalized = airline_code.strip().upper()
    if not _AIRLINE_CODE_RE.fullmatch(normalized):
        raise ValueError("airline_code must be a 2-3 character alphanumeric IATA code")
    return normalized


def rank_policy_chunks_bm25(
    query: str,
    documents: Sequence[PolicyChunkDocument],
    *,
    airline_code: str | None = None,
    limit: int = 20,
) -> list[PolicyBM25Match]:
    """Rank policy chunks with BM25, keeping full-corpus stats before airline filtering."""
    normalized_airline = _normalize_airline_code(airline_code)
    filter_fn = (
        (lambda doc: doc.airline_code.upper() == normalized_airline)
        if normalized_airline is not None
        else None
    )
    ranked = rank_bm25_items(
        query,
        documents,
        text_fn=lambda doc: f"{doc.airline_code} {doc.section_heading} {doc.content}",
        id_fn=lambda doc: doc.chunk_id,
        filter_fn=filter_fn,
        limit=limit,
    )
    return [
        PolicyBM25Match(
            chunk_id=doc.chunk_id,
            airline_code=doc.airline_code,
            section_heading=doc.section_heading,
            source_path=doc.source_path,
            content=doc.content,
            score=score,
        )
        for doc, score in ranked
    ]


def search_policy_bm25_with_connection(
    connection,
    query: str,
    *,
    airline_code: str | None = None,
    limit: int = 20,
) -> list[PolicyBM25Match]:
    """Load all policy chunks for full-corpus BM25 stats, then filter by airline_code."""
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            SELECT c.id AS chunk_id, c.airline_code, c.section_heading,
                   d.source_path, c.content
            FROM policy_chunks c
            JOIN policy_documents d ON d.id = c.document_id
            ORDER BY c.id
            """
        )
        documents = [PolicyChunkDocument(**row) for row in cursor.fetchall()]
    return rank_policy_chunks_bm25(query, documents, airline_code=airline_code, limit=limit)


def _policy_hnsw_sql(filtered: bool) -> str:
    airline_clause = "AND c.airline_code = %s" if filtered else ""
    return f"""
        WITH nearest AS MATERIALIZED (
            SELECT c.id AS chunk_id, c.document_id, c.airline_code, c.section_heading,
                   c.content, c.embedding <=> %s::vector AS distance
            FROM policy_chunks c
            WHERE c.embedding IS NOT NULL AND vector_norm(c.embedding) > 0
              {airline_clause}
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        )
        SELECT n.chunk_id, n.airline_code, n.section_heading, d.source_path, n.content, n.distance
        FROM nearest n
        JOIN policy_documents d ON d.id = n.document_id
        ORDER BY n.distance, n.chunk_id
    """


def _policy_exact_sql(filtered: bool) -> str:
    airline_clause = "AND c.airline_code = %s" if filtered else ""
    return f"""
        SELECT c.id AS chunk_id, c.airline_code, c.section_heading, d.source_path,
               c.content, c.embedding <=> %s::vector AS distance
        FROM policy_chunks c
        JOIN policy_documents d ON d.id = c.document_id
        WHERE c.embedding IS NOT NULL AND vector_norm(c.embedding) > 0
          {airline_clause}
        ORDER BY (c.embedding <=> %s::vector) + 0, c.id
        LIMIT %s
    """


def search_policy_hnsw_with_connection(
    connection,
    query_embedding: Sequence[float],
    *,
    airline_code: str | None = None,
    limit: int = 20,
    min_similarity: float | None = None,
) -> list[PolicyHNSWMatch]:
    """Filtered cosine HNSW retrieval with iterative scan, exact fallback, and similarity floor."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    normalized_airline = _normalize_airline_code(airline_code)
    vector = validate_query_vector(query_embedding)
    threshold = get_min_hnsw_similarity() if min_similarity is None else min_similarity

    filtered = normalized_airline is not None
    params = (
        (vector, normalized_airline, vector, limit)
        if filtered
        else (vector, vector, limit)
    )
    rows = run_hnsw_query_with_fallback(
        connection,
        vector,
        hnsw_sql=_policy_hnsw_sql(filtered),
        exact_sql=_policy_exact_sql(filtered),
        params=params,
        limit=limit,
    )
    matches = [PolicyHNSWMatch(**row) for row in rows]
    return [match for match in matches if match.score >= threshold]


def fuse_policy_candidates(
    bm25_matches: Sequence[PolicyBM25Match],
    hnsw_matches: Sequence[PolicyHNSWMatch],
    *,
    limit: int = 10,
) -> list[PolicyChunkMatch]:
    """Fuse BM25 and HNSW policy chunk candidates with the shared RRF implementation."""
    fused = fuse_ranked_lists(
        bm25_matches,
        hnsw_matches,
        id_fn=lambda match: match.chunk_id,
        limit=limit,
    )
    return [
        PolicyChunkMatch(
            chunk_id=chunk_id,
            airline_code=item.airline_code,
            section_heading=item.section_heading,
            source_path=item.source_path,
            content=item.content,
            rrf_score=score,
            rerank_score=None,
            bm25_rank=bm25_rank,
            hnsw_rank=hnsw_rank,
        )
        for chunk_id, item, score, bm25_rank, hnsw_rank in fused
    ]


def _score_with_reranker(query: str, candidates: Sequence[PolicyChunkMatch], reranker: Any) -> list[float]:
    passages = [f"{c.airline_code} {c.section_heading}: {c.content}" for c in candidates]
    if callable(reranker):
        raw_scores = reranker(query, passages)
    else:
        pairs = [(query, passage) for passage in passages]
        raw_scores = reranker.predict(pairs)
    return [float(score) for score in raw_scores]


def rerank_policy_candidates(
    query: str,
    candidates: Sequence[PolicyChunkMatch],
    *,
    top_k: int = 5,
    reranker: Any = None,
    min_rerank_score: float | None = None,
) -> list[PolicyChunkMatch]:
    """Score candidate chunks with a CrossEncoder and apply a minimum score floor."""
    if not candidates:
        return []
    threshold = get_min_rerank_score() if min_rerank_score is None else min_rerank_score
    model = reranker if reranker is not None else get_reranker_model()
    scores = _score_with_reranker(query, candidates, model)
    if len(scores) != len(candidates):
        raise RuntimeError(
            f"Reranker score count mismatch: expected {len(candidates)}, got {len(scores)}"
        )

    scored = [
        PolicyChunkMatch(
            chunk_id=candidate.chunk_id,
            airline_code=candidate.airline_code,
            section_heading=candidate.section_heading,
            source_path=candidate.source_path,
            content=candidate.content,
            rrf_score=candidate.rrf_score,
            rerank_score=score,
            bm25_rank=candidate.bm25_rank,
            hnsw_rank=candidate.hnsw_rank,
        )
        for candidate, score in zip(candidates, scores)
        if score >= threshold
    ]
    scored.sort(key=lambda item: (-item.rerank_score, -item.rrf_score, item.chunk_id))
    return scored[:top_k]


def search_policy_chunks_with_connection(
    connection,
    query: str,
    *,
    airline_code: str | None = None,
    top_k: int = 5,
    rerank_enabled: bool | None = None,
    reranker: Any = None,
    embed_fn=None,
    min_rrf_score: float | None = None,
    min_rerank_score: float | None = None,
    min_hnsw_similarity: float | None = None,
) -> list[PolicyChunkMatch]:
    """Run hybrid BM25 + HNSW + RRF policy retrieval with optional CrossEncoder reranking."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    normalized_airline = _normalize_airline_code(airline_code)
    use_rerank = is_rerank_enabled() if rerank_enabled is None else rerank_enabled
    candidate_pool = max(20, get_rerank_candidate_pool(), top_k)
    rrf_floor = get_min_rrf_score() if min_rrf_score is None else min_rrf_score

    bm25_matches = search_policy_bm25_with_connection(
        connection, query, airline_code=normalized_airline, limit=candidate_pool,
    )
    event("policy.bm25", airline_code=normalized_airline, candidates=len(bm25_matches))

    event("policy.embedding.start")
    embed = embed_fn or embed_destination_query
    query_embedding = embed(query)
    hnsw_matches = search_policy_hnsw_with_connection(
        connection,
        query_embedding,
        airline_code=normalized_airline,
        limit=candidate_pool,
        min_similarity=min_hnsw_similarity,
    )
    event("policy.hnsw", airline_code=normalized_airline, candidates=len(hnsw_matches))

    fused_limit = max(get_rerank_candidate_pool(), top_k) if use_rerank else top_k
    fused = fuse_policy_candidates(bm25_matches, hnsw_matches, limit=fused_limit)
    event("policy.rrf", candidates=len(fused))

    if use_rerank:
        results = rerank_policy_candidates(
            query, fused, top_k=top_k, reranker=reranker, min_rerank_score=min_rerank_score,
        )
        event("policy.rerank", model=POLICY_RERANK_MODEL, kept=len(results))
        return results

    results = [item for item in fused if item.rrf_score >= rrf_floor]
    return results[:top_k]


def search_policy_chunks(
    query: str,
    *,
    airline_code: str | None = None,
    top_k: int = 5,
    rerank_enabled: bool | None = None,
    reranker: Any = None,
) -> list[PolicyChunkMatch]:
    with get_connection() as connection:
        return search_policy_chunks_with_connection(
            connection,
            query,
            airline_code=airline_code,
            top_k=top_k,
            rerank_enabled=rerank_enabled,
            reranker=reranker,
        )
