"""BM25 keyword retrieval for destination candidates and shared generic ranking."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import math
import re
from typing import Callable, Sequence, TypeVar

from psycopg.rows import dict_row

from scripts.db import get_connection


K1 = 1.2
B = 0.75
_T = TypeVar("_T")


@dataclass(frozen=True)
class DestinationDocument:
    destination_id: int
    city: str
    country: str
    description: str
    airport_code: str | None


@dataclass(frozen=True)
class BM25DestinationMatch:
    destination_id: int
    airport_code: str
    city: str
    country: str
    score: float


def tokenize(text: str) -> list[str]:
    """Case-insensitive Unicode word tokens; no stemming or synonym expansion."""
    return re.findall(r"[^\W_]+", text.casefold())


@lru_cache(maxsize=4096)
def _tokenize_counts(text: str) -> tuple[tuple[tuple[str, int], ...], int]:
    """Return cached immutable (token, count) pairs and total token length."""
    tokens = tokenize(text)
    counts = Counter(tokens)
    return tuple(counts.items()), len(tokens)


def rank_bm25_items(
    query: str,
    items: Sequence[_T],
    *,
    text_fn: Callable[[_T], str],
    id_fn: Callable[[_T], int],
    filter_fn: Callable[[_T], bool] | None = None,
    limit: int = 20,
) -> list[tuple[_T, float]]:
    """Rank arbitrary items with Lucene-style BM25 using full-corpus statistics.

    Query terms are deduplicated. Corpus IDF and average document length always
    include every item; optional ``filter_fn`` is applied before the limit.
    Only positive-score items are returned, ordered by score desc then ID asc.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    query_terms = sorted(set(tokenize(query)))
    if not query_terms or not items:
        return []

    term_counts: list[dict[str, int]] = []
    lengths: list[int] = []
    doc_freq: Counter[str] = Counter()
    for item in items:
        pairs, length = _tokenize_counts(text_fn(item))
        counts = dict(pairs)
        term_counts.append(counts)
        lengths.append(length)
        doc_freq.update(counts.keys())

    average_length = sum(lengths) / len(items)
    if average_length == 0:
        return []

    num_docs = len(items)
    idf = {
        term: math.log1p((num_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
        for term in query_terms
    }

    scored: list[tuple[_T, float]] = []
    for item, counts, length in zip(items, term_counts, lengths):
        if filter_fn is not None and not filter_fn(item):
            continue
        normalization = K1 * (1 - B + B * length / average_length)
        score = sum(
            idf[term] * counts[term] * (K1 + 1) / (counts[term] + normalization)
            for term in query_terms
            if term in counts
        )
        if score > 0:
            scored.append((item, score))

    scored.sort(key=lambda pair: (-pair[1], id_fn(pair[0])))
    return scored[:limit]


def rank_destinations_bm25(
    description: str,
    documents: Sequence[DestinationDocument],
    *,
    limit: int = 20,
    eligible_destination_ids: set[int] | None = None,
) -> list[BM25DestinationMatch]:
    """Return positive-score destinations, highest BM25 score first.

    Uses Lucene-style positive IDF: log(1 + (N - df + 0.5)/(df + 0.5)).
    Query terms are deduplicated. Corpus statistics include all destinations,
    but results without an airport are excluded. Optional eligibility is applied
    before the limit without changing corpus statistics. Ties use destination ID.
    """
    def _is_eligible(document: DestinationDocument) -> bool:
        if document.airport_code is None:
            return False
        if eligible_destination_ids is not None and document.destination_id not in eligible_destination_ids:
            return False
        return True

    ranked = rank_bm25_items(
        description,
        documents,
        text_fn=lambda doc: f"{doc.city} {doc.country} {doc.description}",
        id_fn=lambda doc: doc.destination_id,
        filter_fn=_is_eligible,
        limit=limit,
    )
    return [
        BM25DestinationMatch(
            destination_id=document.destination_id,
            airport_code=document.airport_code,
            city=document.city,
            country=document.country,
            score=score,
        )
        for document, score in ranked
    ]


def search_bm25_with_connection(
    connection, description: str, *, limit: int = 20,
    eligible_destination_ids: set[int] | None = None,
) -> list[BM25DestinationMatch]:
    """Read the destination corpus and rank it without requiring embeddings."""
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            SELECT d.id AS destination_id, d.city, d.country, d.description,
                   a.iata_code AS airport_code
            FROM destinations d
            LEFT JOIN airports a ON a.id = d.airport_id
            ORDER BY d.id
            """
        )
        documents = [DestinationDocument(**row) for row in cursor.fetchall()]
    return rank_destinations_bm25(
        description, documents, limit=limit, eligible_destination_ids=eligible_destination_ids,
    )


def search_bm25_destinations(description: str, *, limit: int = 20) -> list[BM25DestinationMatch]:
    """BM25 candidate retrieval for the destination description in a hybrid request."""
    with get_connection() as connection:
        return search_bm25_with_connection(connection, description, limit=limit)
