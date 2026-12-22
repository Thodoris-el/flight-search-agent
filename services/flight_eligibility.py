"""Shared outbound route and offer eligibility for destination retrieval."""

# Queries using this predicate must alias destinations as d and bind the
# normalized departure-code list followed by the inclusive EUR price ceiling.
# OFFSET 0 retains the correlated filter for ordered HNSW index scans.
FLIGHT_ELIGIBILITY_SQL = """
    d.airport_id IS NOT NULL
    AND EXISTS (
        SELECT 1
        FROM flight_offers fo
        JOIN itineraries outbound ON outbound.flight_offer_id = fo.id
        JOIN LATERAL (
            SELECT origin_airport_id FROM flight_segments
            WHERE itinerary_id = outbound.id ORDER BY segment_order, id LIMIT 1
        ) first_leg ON TRUE
        JOIN LATERAL (
            SELECT destination_airport_id FROM flight_segments
            WHERE itinerary_id = outbound.id ORDER BY segment_order DESC, id DESC LIMIT 1
        ) last_leg ON TRUE
        JOIN airports origin ON origin.id = first_leg.origin_airport_id
        WHERE outbound.direction = 'outbound'
          AND origin.iata_code = ANY(%s)
          AND last_leg.destination_airport_id = d.airport_id
          AND fo.currency = 'EUR' AND fo.price <= %s AND fo.available_seats > 0
        OFFSET 0
    )
"""
