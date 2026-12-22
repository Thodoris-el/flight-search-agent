from psycopg.rows import dict_row

from api.schemas import AirportLocation, HybridFlightSearchRequest, HybridFlightSearchResponse, Location
from scripts.db import get_connection
from scripts.observability import event
from services.airports import resolve_airport_codes
from services.bm25 import BM25DestinationMatch, search_bm25_with_connection
from services.embeddings import embed_destination_query
from services.flight_eligibility import FLIGHT_ELIGIBILITY_SQL
from services.flight_search import build_flight_offers
from services.hnsw import HNSWDestinationMatch, search_hnsw_with_connection
from services.rrf import RRFDestinationMatch, reciprocal_rank_fusion


def resolve_departure_airport_codes(departure: Location) -> list[str]:
    """First hybrid-search step: resolve departure into a list of IATA codes.

    Cities match exactly without case sensitivity and may resolve to several
    airports. Unknown cities return []. Explicit codes pass through without
    a database lookup; syntax and normalization are handled by Pydantic.
    """
    if isinstance(departure, AirportLocation):
        return [departure.airport_code]
    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            return resolve_airport_codes(cursor, departure)


def search_hybrid_destinations(criteria: HybridFlightSearchRequest) -> list[RRFDestinationMatch]:
    """Retrieve 20 candidates per source and return the top 10 fused destinations.

    Both sources apply outbound departure and price eligibility before their
    candidate limits. BM25 can contribute destinations lacking embeddings.
    """
    with get_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            departure_codes = resolve_airport_codes(cursor, criteria.departure)
        return rank_hybrid_with_connection(connection, criteria, departure_codes)


def retrieve_hybrid_components_with_connection(
    connection,
    criteria: HybridFlightSearchRequest,
    departure_codes: list[str],
    *,
    candidate_limit: int = 20,
    rrf_limit: int = 10,
) -> tuple[list[BM25DestinationMatch], list[HNSWDestinationMatch], list[RRFDestinationMatch]]:
    """Run eligibility, BM25, HNSW, and RRF retrieval and return all three rankings."""
    event("hybrid.airports", departure_codes=departure_codes)
    if not departure_codes:
        return [], [], []
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            "SELECT d.id FROM destinations d WHERE " + FLIGHT_ELIGIBILITY_SQL,
            (departure_codes, criteria.max_price),
        )
        eligible_ids = {row["id"] for row in cursor.fetchall()}
    event("hybrid.eligible", destinations=len(eligible_ids))
    if not eligible_ids:
        return [], [], []
    bm25_matches = search_bm25_with_connection(
        connection, criteria.destination_description,
        limit=candidate_limit, eligible_destination_ids=eligible_ids,
    )
    event("hybrid.bm25", candidates=len(bm25_matches))
    event("hybrid.embedding.start")
    embedding = embed_destination_query(criteria.destination_description)
    hnsw_matches = search_hnsw_with_connection(
        connection, embedding, departure_codes=departure_codes,
        max_price=criteria.max_price, limit=candidate_limit,
    )
    event("hybrid.hnsw", candidates=len(hnsw_matches))
    rrf_matches = reciprocal_rank_fusion(bm25_matches, hnsw_matches, limit=rrf_limit)
    event("hybrid.rrf", destinations=len(rrf_matches), ranking=rrf_matches)
    return bm25_matches, hnsw_matches, rrf_matches


def rank_hybrid_with_connection(connection, criteria, departure_codes) -> list[RRFDestinationMatch]:
    _, _, matches = retrieve_hybrid_components_with_connection(connection, criteria, departure_codes)
    return matches


def search_hybrid_with_connection(connection, criteria: HybridFlightSearchRequest) -> HybridFlightSearchResponse:
    with connection.cursor(row_factory=dict_row) as cursor:
        departure_codes = resolve_airport_codes(cursor, criteria.departure)
    matches = rank_hybrid_with_connection(connection, criteria, departure_codes)
    if not matches:
        return HybridFlightSearchResponse(offers=[])
    # Select one cheapest offer per ranked destination in a single query, then
    # hydrate all its outbound/return segments without another query per offer.
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            WITH chosen AS (
                SELECT ranked.rank, d.id AS destination_id, cheapest.*
                FROM unnest(%s::bigint[]) WITH ORDINALITY AS ranked(destination_id, rank)
                JOIN destinations d ON d.id = ranked.destination_id
                JOIN LATERAL (
                    SELECT fo.* FROM flight_offers fo
                    WHERE fo.currency = 'EUR' AND fo.price <= %s AND fo.available_seats > 0
                      AND EXISTS (
                        SELECT 1 FROM itineraries outbound
                        JOIN LATERAL (
                            SELECT origin_airport_id FROM flight_segments
                            WHERE itinerary_id = outbound.id ORDER BY segment_order, id LIMIT 1
                        ) first_leg ON TRUE
                        JOIN LATERAL (
                            SELECT destination_airport_id FROM flight_segments
                            WHERE itinerary_id = outbound.id ORDER BY segment_order DESC, id DESC LIMIT 1
                        ) last_leg ON TRUE
                        JOIN airports origin ON origin.id = first_leg.origin_airport_id
                        WHERE outbound.flight_offer_id = fo.id AND outbound.direction = 'outbound'
                          AND origin.iata_code = ANY(%s)
                          AND last_leg.destination_airport_id = d.airport_id
                      )
                    ORDER BY fo.price, fo.id LIMIT 1
                ) cheapest ON TRUE
            )
            SELECT fo.destination_id, fo.id AS offer_id, fo.price, fo.currency, fo.cabin,
                   fo.available_seats, fo.refundable, fo.checked_baggage,
                   i.id AS itinerary_id, i.direction,
                   origin.iata_code AS origin_code, origin.city AS origin_city,
                   destination.iata_code AS destination_code, destination.city AS destination_city,
                   airline.iata_code AS airline_code, s.flight_number,
                   s.departure_time, s.arrival_time, s.segment_order
            FROM chosen fo
            JOIN itineraries i ON i.flight_offer_id = fo.id
            JOIN flight_segments s ON s.itinerary_id = i.id
            JOIN airports origin ON origin.id = s.origin_airport_id
            JOIN airports destination ON destination.id = s.destination_airport_id
            JOIN airlines airline ON airline.id = s.airline_id
            ORDER BY fo.rank, CASE i.direction WHEN 'outbound' THEN 0 ELSE 1 END,
                     i.id, s.segment_order, s.id
            """,
            ([match.destination_id for match in matches], criteria.max_price, departure_codes),
        )
        rows = cursor.fetchall()
    destination_by_offer = {row["offer_id"]: row["destination_id"] for row in rows}
    match_by_destination = {match.destination_id: match for match in matches}
    offers = build_flight_offers(rows)
    for offer in offers:
        match = match_by_destination[destination_by_offer[offer["offer_id"]]]
        offer.update(destination_id=match.destination_id, rrf_score=match.score,
                     bm25_rank=match.bm25_rank, hnsw_rank=match.hnsw_rank)
    return HybridFlightSearchResponse(offers=offers)


def search_hybrid_flights(criteria: HybridFlightSearchRequest) -> HybridFlightSearchResponse:
    with get_connection() as connection:
        return search_hybrid_with_connection(connection, criteria)
