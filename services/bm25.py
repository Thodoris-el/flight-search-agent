"""BM25 keyword retrieval for destination candidates, before rank fusion."""

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Sequence

from psycopg.rows import dict_row

from scripts.db import get_connection


K1 = 1.2
B = 0.75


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
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    query_terms = sorted(set(tokenize(description)))
    if not query_terms or not documents:
        return []
    frequencies = [
        Counter(tokenize(f"{document.city} {document.country} {document.description}"))
        for document in documents
    ]
    lengths = [sum(frequency.values()) for frequency in frequencies]
    average_length = sum(lengths) / len(documents)
    if average_length == 0:
        return []
    document_frequency = Counter(
        term for frequency in frequencies for term in frequency
    )
    idf = {
        term: math.log1p((len(documents) - document_frequency[term] + 0.5)
                        / (document_frequency[term] + 0.5))
        for term in query_terms
    }
    matches = []
    for document, frequency, length in zip(documents, frequencies, lengths):
        if document.airport_code is None:
            continue
        if eligible_destination_ids is not None and document.destination_id not in eligible_destination_ids:
            continue
        normalization = K1 * (1 - B + B * length / average_length)
        score = sum(
            idf[term] * frequency[term] * (K1 + 1) / (frequency[term] + normalization)
            for term in query_terms if frequency[term]
        )
        if score > 0:
            matches.append(BM25DestinationMatch(
                destination_id=document.destination_id,
                airport_code=document.airport_code,
                city=document.city,
                country=document.country,
                score=score,
            ))
    matches.sort(key=lambda match: (-match.score, match.destination_id))
    return matches[:limit]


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
