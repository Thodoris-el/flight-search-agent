from scripts.observability import event

from psycopg.rows import dict_row

from api.schemas import FlightSearchRequest, FlightSearchResponse
from scripts.db import get_connection
from services.airports import resolve_airport_codes


def search_with_connection(connection, criteria: FlightSearchRequest) -> FlightSearchResponse:
    """Resolve cities and fetch the five cheapest complete matching offers."""
    with connection.cursor(row_factory=dict_row) as cursor:
        departure_codes = resolve_airport_codes(cursor, criteria.departure)
        destination_codes = resolve_airport_codes(cursor, criteria.destination)
        event("search.airports", departure_codes=departure_codes, destination_codes=destination_codes)
        if not departure_codes or not destination_codes:
            return FlightSearchResponse(offers=[])

        cursor.execute(
            """
            WITH cheapest AS (
                SELECT fo.*
                FROM flight_offers fo
                WHERE fo.currency = 'EUR' AND fo.price <= %s AND fo.available_seats > 0
                  AND EXISTS (
                    SELECT 1
                    FROM itineraries outbound
                    JOIN LATERAL (
                        SELECT origin_airport_id
                        FROM flight_segments
                        WHERE itinerary_id = outbound.id
                        ORDER BY segment_order, id
                        LIMIT 1
                    ) first_leg ON TRUE
                    JOIN LATERAL (
                        SELECT destination_airport_id
                        FROM flight_segments
                        WHERE itinerary_id = outbound.id
                        ORDER BY segment_order DESC, id DESC
                        LIMIT 1
                    ) last_leg ON TRUE
                    JOIN airports origin ON origin.id = first_leg.origin_airport_id
                    JOIN airports destination ON destination.id = last_leg.destination_airport_id
                    WHERE outbound.flight_offer_id = fo.id
                      AND outbound.direction = 'outbound'
                      AND origin.iata_code = ANY(%s)
                      AND destination.iata_code = ANY(%s)
                  )
                ORDER BY fo.price, fo.id
                LIMIT 5
            )
            SELECT fo.id AS offer_id, fo.price, fo.currency, fo.cabin,
                   fo.available_seats, fo.refundable, fo.checked_baggage,
                   i.id AS itinerary_id, i.direction,
                   origin.iata_code AS origin_code, origin.city AS origin_city,
                   destination.iata_code AS destination_code, destination.city AS destination_city,
                   airline.iata_code AS airline_code, s.flight_number,
                   s.departure_time, s.arrival_time, s.segment_order
            FROM cheapest fo
            JOIN itineraries i ON i.flight_offer_id = fo.id
            JOIN flight_segments s ON s.itinerary_id = i.id
            JOIN airports origin ON origin.id = s.origin_airport_id
            JOIN airports destination ON destination.id = s.destination_airport_id
            JOIN airlines airline ON airline.id = s.airline_id
            ORDER BY fo.price, fo.id,
                     CASE i.direction WHEN 'outbound' THEN 0 ELSE 1 END,
                     i.id, s.segment_order, s.id
            """,
            (criteria.max_price, departure_codes, destination_codes),
        )
        return FlightSearchResponse(offers=build_flight_offers(cursor.fetchall()))


def build_flight_offers(rows):
    """Group ordered database segment rows into complete flight offers."""
    offers = {}
    itineraries = {}
    for row in rows:
        offer_id = row["offer_id"]
        if offer_id not in offers:
            offers[offer_id] = {
                key: row[key] for key in (
                    "offer_id", "price", "currency", "cabin", "available_seats",
                    "refundable", "checked_baggage",
                )
            }
            offers[offer_id]["itineraries"] = []
        itinerary_id = row["itinerary_id"]
        if itinerary_id not in itineraries:
            itineraries[itinerary_id] = {"direction": row["direction"], "segments": []}
            offers[offer_id]["itineraries"].append(itineraries[itinerary_id])
        itineraries[itinerary_id]["segments"].append({
            "origin": {"airport_code": row["origin_code"], "city": row["origin_city"]},
            "destination": {"airport_code": row["destination_code"], "city": row["destination_city"]},
            **{key: row[key] for key in (
                "airline_code", "flight_number", "departure_time", "arrival_time", "segment_order",
            )},
        })
    return list(offers.values())


def search_flights(criteria: FlightSearchRequest) -> FlightSearchResponse:
    with get_connection() as connection:
        return search_with_connection(connection, criteria)
