-- ============================================================
-- AIRPORTS
-- ============================================================

CREATE INDEX idx_airports_city
    ON airports (lower(city));

CREATE INDEX idx_airports_country_code
    ON airports (country_code);


-- ============================================================
-- DESTINATIONS
-- ============================================================

CREATE INDEX idx_destinations_airport_id
    ON destinations (airport_id);

CREATE INDEX idx_destinations_city
    ON destinations (lower(city));

CREATE INDEX idx_destinations_country
    ON destinations (country);

CREATE INDEX idx_destinations_embedding
    ON destinations
    USING hnsw (embedding vector_cosine_ops);


-- ============================================================
-- FLIGHT OFFERS
-- ============================================================

CREATE INDEX idx_flight_offers_price
    ON flight_offers (price);

CREATE INDEX idx_flight_offers_cabin_price
    ON flight_offers (cabin, price);


-- ============================================================
-- ITINERARIES
-- ============================================================

CREATE INDEX idx_itineraries_flight_offer_id
    ON itineraries (flight_offer_id);

CREATE INDEX idx_itineraries_offer_direction
    ON itineraries (
        flight_offer_id,
        direction
    );


-- ============================================================
-- FLIGHT SEGMENTS
-- ============================================================

CREATE INDEX idx_segments_itinerary_id
    ON flight_segments (itinerary_id);

CREATE INDEX idx_segments_airline_id
    ON flight_segments (airline_id);

CREATE INDEX idx_segments_route_departure
    ON flight_segments (
        origin_airport_id,
        destination_airport_id,
        departure_time
    );

CREATE INDEX idx_segments_itinerary_order
    ON flight_segments (
        itinerary_id,
        segment_order
    );


-- ============================================================
-- POLICY DOCUMENTS & CHUNKS
-- ============================================================

CREATE INDEX IF NOT EXISTS idx_policy_documents_airline_code
    ON policy_documents (airline_code);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_document_id
    ON policy_chunks (document_id);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_airline_code
    ON policy_chunks (airline_code);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks
    USING hnsw (embedding vector_cosine_ops);