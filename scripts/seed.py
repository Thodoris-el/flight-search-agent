import argparse
from datetime import datetime, timezone

from scripts.db import get_connection
from scripts.seed_airports import seed_airports
from scripts.seed_airlines import seed_airlines
from scripts.seed_destinations import seed_destinations
from scripts.generate_flights import generate_flights


def clear_generated_flights(cursor):
    print("Clearing existing flight offers...")

    # Because:
    #
    # flight_offers
    #    ↓ ON DELETE CASCADE
    # itineraries
    #    ↓ ON DELETE CASCADE
    # flight_segments
    #
    # deleting offers clears all generated flight data.

    cursor.execute(
        """
        DELETE FROM flight_offers
        """
    )


def parse_start_date(value):
    try:
        result = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use YYYY-MM-DD or an ISO timestamp with timezone") from error
    if len(value) == 10:
        result = result.replace(tzinfo=timezone.utc)
    if result.tzinfo is None or result.utcoffset() is None:
        raise argparse.ArgumentTypeError("Timestamps must include a timezone")
    return result


def main():
    parser = argparse.ArgumentParser(description="Replace mock flights and seed reference data")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-date", type=parse_start_date, help="Default: today at midnight UTC")
    parser.add_argument("--round-trip-ratio", type=float, default=0.5)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be non-negative")
    if not 0 <= args.round_trip_ratio <= 1:
        parser.error("--round-trip-ratio must be between 0 and 1")

    print("Connecting to PostgreSQL...")

    with get_connection() as connection:
        with connection.cursor() as cursor:

            seed_airports(cursor)

            seed_airlines(cursor)

            seed_destinations(cursor)

            clear_generated_flights(cursor)

            generate_flights(
                cursor,
                count=args.count,
                seed=args.seed,
                start_date=args.start_date,
                round_trip_ratio=args.round_trip_ratio,
            )

        connection.commit()

    print()
    print("==============================")
    print("Database seeded successfully.")
    print("==============================")


if __name__ == "__main__":
    main()
