import random
from datetime import datetime, timedelta, timezone


CABINS = [
    "economy",
    "premium_economy",
    "business",
]


def get_airports(cursor):
    cursor.execute(
        """
        SELECT id, iata_code
        FROM airports
        ORDER BY iata_code
        """
    )

    return {
        code: airport_id
        for airport_id, code in cursor.fetchall()
    }


def get_airlines(cursor):
    cursor.execute(
        """
        SELECT id, iata_code
        FROM airlines
        ORDER BY iata_code
        """
    )

    return {
        code: airline_id
        for airline_id, code in cursor.fetchall()
    }


def create_offer(cursor, rng):
    cursor.execute(
        """
        INSERT INTO flight_offers (
            price,
            currency,
            cabin,
            available_seats,
            refundable,
            checked_baggage
        )
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            round(rng.uniform(40, 1500), 2),
            "EUR",
            rng.choice(CABINS),
            rng.randint(1, 20),
            rng.choice([True, False]),
            rng.choice([True, False]),
        ),
    )

    return cursor.fetchone()[0]


def create_itinerary(cursor, offer_id, direction):
    cursor.execute(
        """
        INSERT INTO itineraries (
            flight_offer_id,
            direction
        )
        VALUES (%s, %s)
        RETURNING id
        """,
        (offer_id, direction),
    )

    return cursor.fetchone()[0]


def create_segment(
    cursor,
    itinerary_id,
    airline_id,
    airline_code,
    origin_id,
    destination_id,
    departure,
    order,
    rng,
):
    duration = timedelta(
        hours=rng.randint(1, 5),
        minutes=rng.choice([0, 15, 30, 45]),
    )

    arrival = departure + duration

    cursor.execute(
        """
        INSERT INTO flight_segments (
            itinerary_id,
            airline_id,
            origin_airport_id,
            destination_airport_id,
            flight_number,
            departure_time,
            arrival_time,
            segment_order
        )
        VALUES (
            %s, %s, %s, %s,
            %s, %s, %s, %s
        )
        """,
        (
            itinerary_id,
            airline_id,
            origin_id,
            destination_id,
            f"{airline_code}{rng.randint(100, 9999)}",
            departure,
            arrival,
            order,
        ),
    )

    return arrival


def generate_itinerary(
    cursor, offer_id, direction, airports, airlines,
    origin, destination, departure, rng,
):
    itinerary_id = create_itinerary(cursor, offer_id, direction)
    airline_code = rng.choice(list(airlines))
    route = [origin, destination]
    # Approximately 30% of itineraries have one connection.
    if rng.random() < 0.30:
        connection = rng.choice([
            code for code in airports if code not in {origin, destination}
        ])
        route.insert(1, connection)

    for order, (leg_origin, leg_destination) in enumerate(
        zip(route, route[1:]), start=1,
    ):
        arrival = create_segment(
            cursor, itinerary_id, airlines[airline_code], airline_code,
            airports[leg_origin], airports[leg_destination], departure, order, rng,
        )
        if order < len(route) - 1:
            departure = arrival + timedelta(
                hours=rng.randint(1, 4), minutes=rng.choice([0, 15, 30]),
            )
    return arrival


def generate_flights(cursor, count=1000, *, seed=42, start_date=None, round_trip_ratio=0.5):
    """Generate repeatable mock offers for a fixed seed and aware start date.

    Generated row IDs depend on the database sequence state. Flight durations
    and airline routes are synthetic, rather than real-world schedules.
    """
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if not 0 <= round_trip_ratio <= 1:
        raise ValueError("round_trip_ratio must be between 0 and 1")
    if start_date is None:
        start_date = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0,
        )
    if start_date.tzinfo is None or start_date.utcoffset() is None:
        raise ValueError("start_date must include a timezone")
    start_date = start_date.astimezone(timezone.utc)
    rng = random.Random(seed)

    airports = get_airports(cursor)
    airlines = get_airlines(cursor)

    if len(airports) < 3:
        raise RuntimeError(
            "At least 3 airports are required."
        )

    if not airlines:
        raise RuntimeError(
            "At least one airline is required."
        )

    airport_codes = list(airports)

    print(f"Generating {count} flight offers...")

    for number in range(1, count + 1):
        origin, destination = rng.sample(
            airport_codes,
            2,
        )

        departure = start_date + timedelta(
            days=rng.randint(1, 180),
            hours=rng.randint(0, 23),
            minutes=rng.choice([0, 15, 30, 45]),
        )

        offer_id = create_offer(cursor, rng)
        outbound_arrival = generate_itinerary(
            cursor, offer_id, "outbound", airports, airlines,
            origin, destination, departure, rng,
        )
        if rng.random() < round_trip_ratio:
            return_departure = outbound_arrival + timedelta(days=rng.randint(3, 14))
            generate_itinerary(
                cursor, offer_id, "return", airports, airlines,
                destination, origin, return_departure, rng,
            )

        if number % 100 == 0:
            print(
                f"  {number}/{count} generated"
            )

    print("Flight generation complete.")
