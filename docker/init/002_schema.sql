-- ============================================================
-- AIRPORTS
-- ============================================================

CREATE TABLE airports (
    id BIGSERIAL PRIMARY KEY,

    iata_code VARCHAR(3) UNIQUE NOT NULL,
    icao_code VARCHAR(4) UNIQUE,

    name TEXT NOT NULL,
    city TEXT NOT NULL,
    country TEXT NOT NULL,
    country_code VARCHAR(2),

    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,

    timezone TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ============================================================
-- AIRLINES
-- ============================================================

CREATE TABLE airlines (
    id BIGSERIAL PRIMARY KEY,

    iata_code VARCHAR(3) UNIQUE NOT NULL,
    icao_code VARCHAR(4),

    name TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ============================================================
-- DESTINATIONS
--
-- Used primarily for semantic/vector search.
-- Example:
-- "somewhere warm, romantic and near the sea"
-- ============================================================

CREATE TABLE destinations (
    id BIGSERIAL PRIMARY KEY,

    city TEXT NOT NULL,
    country TEXT NOT NULL,

    airport_id BIGINT REFERENCES airports(id)
        ON DELETE SET NULL,

    description TEXT NOT NULL,

    -- Change dimension later depending on embedding model.
    embedding VECTOR(384),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ============================================================
-- FLIGHT OFFERS
--
-- Represents something the user can purchase.
--
-- Example:
-- ATH -> IST -> HND
-- HND -> IST -> ATH
-- €620
-- ============================================================

CREATE TABLE flight_offers (
    id BIGSERIAL PRIMARY KEY,

    price NUMERIC(10, 2) NOT NULL
        CHECK (price >= 0),

    currency VARCHAR(3) NOT NULL DEFAULT 'EUR',

    cabin VARCHAR(30) NOT NULL DEFAULT 'economy',

    available_seats INTEGER NOT NULL DEFAULT 0
        CHECK (available_seats >= 0),

    refundable BOOLEAN NOT NULL DEFAULT FALSE,

    checked_baggage BOOLEAN NOT NULL DEFAULT FALSE,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ============================================================
-- ITINERARIES
--
-- A flight offer can have:
--
-- outbound
-- return
--
-- ============================================================

CREATE TABLE itineraries (
    id BIGSERIAL PRIMARY KEY,

    flight_offer_id BIGINT NOT NULL
        REFERENCES flight_offers(id)
        ON DELETE CASCADE,

    direction VARCHAR(20) NOT NULL
        CHECK (direction IN ('outbound', 'return')),

    UNIQUE (flight_offer_id, direction)
);


-- ============================================================
-- FLIGHT SEGMENTS
--
-- Each itinerary consists of one or more segments.
--
-- Direct:
-- ATH -> LHR
--
-- Connecting:
-- ATH -> IST
-- IST -> HND
-- ============================================================

CREATE TABLE flight_segments (
    id BIGSERIAL PRIMARY KEY,

    itinerary_id BIGINT NOT NULL
        REFERENCES itineraries(id)
        ON DELETE CASCADE,

    airline_id BIGINT NOT NULL
        REFERENCES airlines(id),

    origin_airport_id BIGINT NOT NULL
        REFERENCES airports(id),

    destination_airport_id BIGINT NOT NULL
        REFERENCES airports(id),

    flight_number VARCHAR(10) NOT NULL,

    departure_time TIMESTAMPTZ NOT NULL,
    arrival_time TIMESTAMPTZ NOT NULL,

    segment_order INTEGER NOT NULL DEFAULT 1
        CHECK (segment_order > 0),

    CHECK (arrival_time > departure_time),

    CHECK (origin_airport_id <> destination_airport_id),

    UNIQUE (itinerary_id, segment_order)
);


ALTER TABLE destinations
ADD CONSTRAINT destinations_airport_unique
UNIQUE (airport_id);


-- ============================================================
-- POLICY DOCUMENTS & CHUNKS (RAG)
-- ============================================================

CREATE TABLE IF NOT EXISTS policy_documents (
    id BIGSERIAL PRIMARY KEY,

    airline_code VARCHAR(3) NOT NULL
        REFERENCES airlines(iata_code)
        ON DELETE CASCADE,

    source_path TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    effective_date DATE,

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policy_chunks (
    id BIGSERIAL PRIMARY KEY,

    document_id BIGINT NOT NULL
        REFERENCES policy_documents(id)
        ON DELETE CASCADE,

    airline_code VARCHAR(3) NOT NULL
        REFERENCES airlines(iata_code)
        ON DELETE CASCADE,

    section_heading TEXT NOT NULL,
    chunk_index INTEGER NOT NULL
        CHECK (chunk_index >= 0),

    content TEXT NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    effective_date DATE,

    embedding VECTOR(384),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (document_id, chunk_index)
);