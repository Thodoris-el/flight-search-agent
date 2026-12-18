"""Filtered HNSW retrieval with iterative scans and an exact underfill fallback."""

from dataclasses import dataclass
from decimal import Decimal
import math
import re
from typing import Sequence

from psycopg.rows import dict_row

from api.schemas import Price
from pydantic import TypeAdapter
from scripts.db import get_connection
from services.embeddings import EMBEDDING_DIMENSIONS, embed_destination_query
from services.flight_eligibility import FLIGHT_ELIGIBILITY_SQL


@dataclass(frozen=True)
class HNSWDestinationMatch:
    destination_id: int
    airport_code: str
    city: str
    country: str
    distance: float

    @property
    def score(self) -> float:
        return 1.0 - self.distance


# Keep eligibility inside the candidate query. Limiting first and filtering
# afterward would prevent the index scan from finding further eligible rows.
# OFFSET 0 keeps EXISTS correlated instead of letting a semi-join rewrite
# replace the ordered HNSW path with an eligibility join followed by a sort.
ELIGIBILITY_SQL = """
    d.embedding IS NOT NULL AND vector_norm(d.embedding) > 0
    AND
""" + FLIGHT_ELIGIBILITY_SQL

HNSW_SQL = """
    WITH nearest AS MATERIALIZED (
        SELECT d.id AS destination_id, d.airport_id, d.city, d.country,
               d.embedding <=> %s::vector AS distance
        FROM destinations d
        WHERE """ + ELIGIBILITY_SQL + """
        ORDER BY d.embedding <=> %s::vector
        LIMIT %s
    )
    SELECT n.destination_id, a.iata_code AS airport_code, n.city, n.country, n.distance
    FROM nearest n JOIN airports a ON a.id = n.airport_id
    ORDER BY n.distance, n.destination_id
"""

# Adding zero intentionally prevents this ORDER BY from using an approximate
# vector index. Every eligible embedded destination participates in the sort.
EXACT_SQL = """
    SELECT d.id AS destination_id, a.iata_code AS airport_code, d.city, d.country,
           d.embedding <=> %s::vector AS distance
    FROM destinations d JOIN airports a ON a.id = d.airport_id
    WHERE """ + ELIGIBILITY_SQL + """
    ORDER BY (d.embedding <=> %s::vector) + 0, d.id
    LIMIT %s
"""

SCAN_SETTINGS = {
    "hnsw.iterative_scan": "strict_order",
    "hnsw.ef_search": "80",
    "hnsw.max_scan_tuples": "20000",
    "hnsw.scan_mem_multiplier": "2",
}


def validate_query_vector(embedding: Sequence[float]) -> str:
    values = [float(value) for value in embedding]
    if len(values) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"query embedding must have {EMBEDDING_DIMENSIONS} dimensions")
    if not all(math.isfinite(value) and abs(value) <= 3.402823466e38 for value in values):
        raise ValueError("query embedding values must be finite float32 values")
    norm = math.hypot(*values)
    if norm == 0:
        raise ValueError("query embedding must be non-zero for cosine search")
    # Normalization also avoids tiny or very large vectors during float32 casts.
    return "[" + ",".join(str(value / norm) for value in values) + "]"


def search_hnsw_with_connection(
    connection, query_embedding: Sequence[float], *, departure_codes: list[str],
    max_price: Decimal, limit: int = 20,
) -> list[HNSWDestinationMatch]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    vector = validate_query_vector(query_embedding)
    max_price = TypeAdapter(Price).validate_python(max_price)
    if not departure_codes:
        return []
    if any(not isinstance(code, str) or not re.fullmatch(r"[A-Z]{3}", code) for code in departure_codes):
        raise ValueError("departure_codes must contain normalized IATA codes")
    params = (vector, departure_codes, max_price, vector, limit)
    # Works with autocommit connections too; nested calls use a savepoint.
    with connection.transaction():
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            version = cursor.fetchone()
            if not version or tuple(int(part) for part in version["extversion"].split(".")[:3]) < (0, 8, 0):
                raise RuntimeError("Filtered HNSW retrieval requires pgvector >= 0.8.0")
            # Load vector's GUC defaults before saving caller settings.
            cursor.execute("SELECT %s::vector", (vector,))
            previous = {}
            for setting, value in SCAN_SETTINGS.items():
                cursor.execute("SELECT current_setting(%s) AS value", (setting,))
                previous[setting] = cursor.fetchone()["value"]
                cursor.execute("SELECT set_config(%s, %s, true)", (setting, value))
            cursor.execute(HNSW_SQL, params)
            rows = cursor.fetchall()
            if len(rows) < limit:
                cursor.execute(EXACT_SQL, params)
                rows = cursor.fetchall()
            # SET LOCAL lasts until the outer transaction ends. Restore explicitly
            # so a caller already in a transaction does not inherit these settings.
            for setting, value in previous.items():
                cursor.execute("SELECT set_config(%s, %s, true)", (setting, value))
    return [HNSWDestinationMatch(**row) for row in rows]


def search_hnsw_destinations(
    description: str, *, departure_codes: list[str], max_price: Decimal, limit: int = 20,
) -> list[HNSWDestinationMatch]:
    embedding = embed_destination_query(description)
    with get_connection() as connection:
        return search_hnsw_with_connection(
            connection, embedding, departure_codes=departure_codes, max_price=max_price, limit=limit,
        )
