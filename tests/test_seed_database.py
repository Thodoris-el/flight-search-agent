import contextlib
import io
import os
from pathlib import Path
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch


@unittest.skipUnless(os.getenv("FLIGHT_TEST_DATABASE_URL"), "Set FLIGHT_TEST_DATABASE_URL for PostgreSQL checks")
class SeedDatabaseTests(unittest.TestCase):
    def setUp(self):
        import psycopg
        from psycopg import sql
        from scripts.seed_airports import seed_airports
        from scripts.seed_airlines import seed_airlines
        from scripts.seed_destinations import seed_destinations

        self.connection = psycopg.connect(os.environ["FLIGHT_TEST_DATABASE_URL"], connect_timeout=5)
        self.addCleanup(self.connection.close)
        self.addCleanup(self.connection.rollback)
        self.cursor = self.connection.cursor()
        root = Path(__file__).resolve().parents[1]
        self.cursor.execute((root / "docker" / "init" / "001_extensions.sql").read_text(encoding="utf-8"))
        schema = sql.Identifier("seed_test_" + uuid.uuid4().hex)
        self.cursor.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        self.cursor.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(schema))
        for filename in ("002_schema.sql", "003_indexes.sql"):
            self.cursor.execute((root / "docker" / "init" / filename).read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            seed_airports(self.cursor)
            seed_airlines(self.cursor)
            seed_destinations(self.cursor)

    def test_upserts_preserve_embeddings_and_invalidate_changed_source_fields(self):
        from psycopg import sql
        from scripts.seed_airports import seed_airports
        from scripts.seed_airlines import seed_airlines
        from scripts.seed_destinations import seed_destinations

        vector = "[" + ",".join(["1"] * 384) + "]"
        self.cursor.execute("UPDATE destinations SET embedding = %s::vector", (vector,))
        with contextlib.redirect_stdout(io.StringIO()):
            seed_airports(self.cursor)
            seed_airlines(self.cursor)
            seed_destinations(self.cursor)
        for table, expected in (("airports", 11), ("airlines", 7), ("destinations", 10)):
            self.cursor.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table)))
            self.assertEqual(self.cursor.fetchone()[0], expected)
        self.cursor.execute("SELECT count(*) FROM destinations WHERE embedding IS NOT NULL")
        self.assertEqual(self.cursor.fetchone()[0], 10)
        for field in ("city", "country", "description"):
            with self.subTest(field=field):
                self.cursor.execute("UPDATE destinations SET embedding = %s::vector", (vector,))
                self.cursor.execute(sql.SQL(
                    "UPDATE destinations SET {} = 'changed' WHERE city = 'Athens'"
                ).format(sql.Identifier(field)))
                with contextlib.redirect_stdout(io.StringIO()):
                    seed_destinations(self.cursor)
                self.cursor.execute("SELECT city FROM destinations WHERE embedding IS NULL")
                self.assertEqual(self.cursor.fetchall(), [("Athens",)])

    def test_seed_replacement_and_cascade(self):
        from scripts.generate_flights import generate_flights
        from scripts.seed import clear_generated_flights

        with contextlib.redirect_stdout(io.StringIO()):
            generate_flights(self.cursor, count=20, round_trip_ratio=1,
                             start_date=datetime(2026, 10, 4, tzinfo=timezone.utc))
        self.cursor.execute("SELECT count(*) FROM itineraries WHERE direction = 'return'")
        self.assertEqual(self.cursor.fetchone()[0], 20)
        with contextlib.redirect_stdout(io.StringIO()):
            clear_generated_flights(self.cursor)
        for table in ("flight_offers", "itineraries", "flight_segments"):
            self.cursor.execute(f"SELECT count(*) FROM {table}")
            self.assertEqual(self.cursor.fetchone()[0], 0)

    def test_seed_entry_point_creates_requested_dataset(self):
        from scripts import seed

        # Keep main's writes inside the test transaction so cleanup rolls them back.
        connection = self.connection

        class TestTransaction:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def cursor(self):
                return connection.cursor()

            def commit(self):
                pass

        with patch.object(seed, "get_connection", return_value=TestTransaction()), \
                patch("sys.argv", ["seed", "--count", "1000", "--start-date", "2026-10-04"]), \
                contextlib.redirect_stdout(io.StringIO()):
            seed.main()
        self.cursor.execute("SELECT count(*) FROM flight_offers")
        self.assertEqual(self.cursor.fetchone()[0], 1000)
        self.cursor.execute("SELECT count(*) FROM itineraries WHERE direction = 'outbound'")
        self.assertEqual(self.cursor.fetchone()[0], 1000)
        self.cursor.execute("SELECT count(*) FROM itineraries WHERE direction = 'return'")
        returning = self.cursor.fetchone()[0]
        self.assertGreater(returning, 0)
        self.assertLess(returning, 1000)

    def create_search_offer(self, price, route, *, currency="EUR", returning=False):
        self.cursor.execute(
            "INSERT INTO flight_offers (price, currency, available_seats) VALUES (%s, %s, 10) RETURNING id",
            (price, currency),
        )
        offer_id = self.cursor.fetchone()[0]
        self.cursor.execute("SELECT id, iata_code FROM airports")
        airports = {code: airport_id for airport_id, code in self.cursor.fetchall()}
        self.cursor.execute("SELECT id FROM airlines ORDER BY id LIMIT 1")
        airline_id = self.cursor.fetchone()[0]
        journeys = [("outbound", route)]
        if returning:
            journeys.append(("return", list(reversed(route))))
        for direction, journey in journeys:
            self.cursor.execute(
                "INSERT INTO itineraries (flight_offer_id, direction) VALUES (%s, %s) RETURNING id",
                (offer_id, direction),
            )
            itinerary_id = self.cursor.fetchone()[0]
            for order, (origin, destination) in enumerate(zip(journey, journey[1:]), 1):
                departure = datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(
                    days=7 if direction == "return" else 0, hours=order * 3,
                )
                self.cursor.execute(
                    """INSERT INTO flight_segments
                    (itinerary_id, airline_id, origin_airport_id, destination_airport_id,
                     flight_number, departure_time, arrival_time, segment_order)
                    VALUES (%s, %s, %s, %s, 'A3100', %s, %s, %s)""",
                    (itinerary_id, airline_id, airports[origin], airports[destination],
                     departure, departure + timedelta(hours=2), order),
                )
        return offer_id

    def search(self, departure, destination, max_price=300):
        from api.schemas import FlightSearchRequest
        from services.flight_search import search_with_connection
        return search_with_connection(self.connection, FlightSearchRequest(
            departure=departure, destination=destination, max_price=max_price,
        ))

    def test_search_resolves_all_city_airports_limits_and_orders_offers(self):
        self.cursor.execute(
            "INSERT INTO airports (iata_code, name, city, country) VALUES ('LGW', 'Gatwick', 'London', 'United Kingdom')"
        )
        offers = []
        for price, airport in ((450, "LHR"), (100, "LGW"), (90, "LHR"), (200, "LGW"),
                               (150, "LHR"), (150, "LGW"), (300, "LHR")):
            offers.append((price, self.create_search_offer(price, ["ATH", airport])))
        self.create_search_offer(1, ["ATH", "LHR"], currency="USD")
        self.create_search_offer(2, ["CDG", "LHR"])
        result = self.search({"type": "city", "city": "aThEnS"}, {"type": "city", "city": "lOnDoN"})
        expected = sorted((price, offer_id) for price, offer_id in offers if price <= 300)[:5]
        self.assertEqual([(offer.price, offer.offer_id) for offer in result.offers], expected)
        self.assertEqual(len(result.offers), 5)
        self.assertEqual({offer.itineraries[0].segments[-1].destination.airport_code for offer in result.offers}, {"LHR", "LGW"})
        airport_result = self.search({"type": "airport", "airport_code": "ATH"},
                                     {"type": "airport", "airport_code": "LHR"}, max_price=90)
        self.assertEqual([offer.price for offer in airport_result.offers], [90])
        malta_offer = self.create_search_offer(110, ["ATH", "MLA"])
        for city_name in ("Malta", "Luqa"):
            resolved = self.search({"type": "city", "city": "Athens"},
                                   {"type": "city", "city": city_name}, max_price=110)
            self.assertEqual([offer.offer_id for offer in resolved.offers], [malta_offer])

    def test_search_uses_whole_outbound_route_and_returns_complete_round_trip(self):
        offer_id = self.create_search_offer(250, ["ATH", "IST", "LHR"], returning=True)
        # A return leg must not make the offer match a reversed outbound search.
        self.assertEqual(self.search({"type": "airport", "airport_code": "LHR"},
                                     {"type": "airport", "airport_code": "ATH"}).offers, [])
        # A connection is neither the departure nor the final destination.
        self.assertEqual(self.search({"type": "airport", "airport_code": "ATH"},
                                     {"type": "airport", "airport_code": "IST"}).offers, [])
        result = self.search({"type": "airport", "airport_code": "ATH"},
                             {"type": "city", "city": "London"}, max_price=250)
        self.assertEqual([offer.offer_id for offer in result.offers], [offer_id])
        self.assertEqual([journey.direction for journey in result.offers[0].itineraries], ["outbound", "return"])
        self.assertEqual([len(journey.segments) for journey in result.offers[0].itineraries], [2, 2])

    def test_search_unknown_locations_and_no_matches_are_empty(self):
        for departure, destination in (
            ({"type": "city", "city": "Missing"}, {"type": "airport", "airport_code": "LHR"}),
            ({"type": "airport", "airport_code": "ATH"}, {"type": "city", "city": "Missing"}),
            ({"type": "airport", "airport_code": "ZZZ"}, {"type": "airport", "airport_code": "LHR"}),
        ):
            self.assertEqual(self.search(departure, destination).offers, [])

    def test_search_api_returns_database_offers(self):
        from fastapi.testclient import TestClient
        from api.main import app

        self.create_search_offer(125, ["ATH", "LHR"])
        with patch("services.flight_search.get_connection", return_value=contextlib.nullcontext(self.connection)), \
                TestClient(app) as client:
            response = client.post("/flights/search", json={
                "departure": {"type": "city", "city": "Athens"},
                "destination": {"type": "airport", "airport_code": "LHR"},
                "max_price": 125,
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["offers"][0]["price"], "125.00")


if __name__ == "__main__":
    unittest.main()
