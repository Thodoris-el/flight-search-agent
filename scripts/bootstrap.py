"""Idempotent database seed, destination embedding, and policy ingestion bootstrap."""

import argparse
import os

from scripts.db import get_connection
from scripts.generate_embeddings import generate_embeddings
from scripts.generate_flights import generate_flights
from scripts.ingest_policies import (
    DEFAULT_POLICIES_DIR,
    ingest_policy_files,
    load_policy_documents,
)
from scripts.seed import clear_generated_flights
from scripts.seed_airlines import seed_airlines
from scripts.seed_airports import seed_airports
from scripts.seed_destinations import seed_destinations


def is_truthy(value: str | None) -> bool:
    return bool(value and value.strip().lower() in {"1", "true", "yes", "on"})


def ingest_policies_for_bootstrap(*, force: bool = False) -> dict[str, int]:
    documents = load_policy_documents(DEFAULT_POLICIES_DIR)
    with get_connection() as connection:
        return ingest_policy_files(connection, documents, force=force, prune=True)


def bootstrap(
    *,
    force: bool = False,
    count: int = 1000,
    seed: int = 42,
    round_trip_ratio: float = 0.5,
) -> dict[str, bool]:
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT EXISTS (SELECT 1 FROM airports)
                   AND EXISTS (SELECT 1 FROM airlines)
                   AND EXISTS (SELECT 1 FROM destinations)
                   AND EXISTS (SELECT 1 FROM flight_offers)
                """
            )
            is_seeded = bool(cursor.fetchone()[0])

            if force or not is_seeded:
                seed_airports(cursor)
                seed_airlines(cursor)
                seed_destinations(cursor)
                clear_generated_flights(cursor)
                generate_flights(
                    cursor,
                    count=count,
                    seed=seed,
                    round_trip_ratio=round_trip_ratio,
                )
                connection.commit()
                seeded = True
            else:
                print("Database already seeded; skipping seed.")
                seeded = False

            cursor.execute("SELECT EXISTS (SELECT 1 FROM destinations WHERE embedding IS NULL)")
            needs_embeddings = bool(cursor.fetchone()[0])

    if force or needs_embeddings:
        generate_embeddings()
        embedded = True
    else:
        print("Destination embeddings already present; skipping embedding generation.")
        embedded = False

    policy_stats = ingest_policies_for_bootstrap(force=force)
    policies_ingested = policy_stats.get("ingested", 0) > 0
    if not policies_ingested:
        print("Airline policy documents already up to date; skipping ingestion.")

    return {
        "seeded": seeded,
        "embedded": embedded,
        "policies_ingested": policies_ingested,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Seed the database, generate destination embeddings, and ingest airline policies if needed",
    )
    parser.add_argument("--force", action="store_true", default=is_truthy(os.getenv("FORCE_SEED")))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--round-trip-ratio", type=float, default=0.5)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be non-negative")
    if not 0 <= args.round_trip_ratio <= 1:
        parser.error("--round-trip-ratio must be between 0 and 1")

    bootstrap(
        force=args.force,
        count=args.count,
        seed=args.seed,
        round_trip_ratio=args.round_trip_ratio,
    )


if __name__ == "__main__":
    main()
