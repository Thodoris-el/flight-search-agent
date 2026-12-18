import contextlib
import io
import random
import unittest
from datetime import datetime, timezone

from scripts.generate_flights import generate_flights


class RecordingCursor:
    """Record generated rows without requiring PostgreSQL."""

    def __init__(self):
        self.offers = []
        self.itineraries = []
        self.segments = []
        self.rows = []

    def execute(self, query, params=None):
        query = " ".join(query.split())
        if "FROM airports" in query:
            self.rows = [(1, "ATH"), (2, "CDG"), (3, "LHR")]
        elif "FROM airlines" in query:
            self.rows = [(1, "A3"), (2, "BA")]
        elif "INSERT INTO flight_offers" in query:
            self.offers.append(params)
            self.rows = [(len(self.offers),)]
        elif "INSERT INTO itineraries" in query:
            self.itineraries.append(params)
            self.rows = [(len(self.itineraries),)]
        elif "INSERT INTO flight_segments" in query:
            self.segments.append(params)
        else:
            raise AssertionError(f"Unexpected query: {query}")

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0]


class FlightGenerationTests(unittest.TestCase):
    def generate(self, **kwargs):
        cursor = RecordingCursor()
        with contextlib.redirect_stdout(io.StringIO()):
            generate_flights(
                cursor, count=100,
                start_date=datetime(2026, 10, 4, tzinfo=timezone.utc), **kwargs,
            )
        return cursor

    def test_fixed_seed_and_date_repeat_contents_without_global_random_changes(self):
        state = random.getstate()
        first = self.generate()
        second = self.generate()
        self.assertEqual(first.offers, second.offers)
        self.assertEqual(first.itineraries, second.itineraries)
        self.assertEqual(first.segments, second.segments)
        self.assertEqual(state, random.getstate())

    def test_round_trips_reverse_routes_and_leave_after_outbound_arrival(self):
        cursor = self.generate(round_trip_ratio=1)
        self.assertEqual(len(cursor.offers), 100)
        self.assertEqual(len(cursor.itineraries), 200)
        journeys = {}
        for itinerary_id, (offer_id, direction) in enumerate(cursor.itineraries, 1):
            segments = sorted(
                (row for row in cursor.segments if row[0] == itinerary_id),
                key=lambda row: row[7],
            )
            self.assertIn(len(segments), (1, 2))
            for order, segment in enumerate(segments, 1):
                self.assertEqual(segment[7], order)
                self.assertNotEqual(segment[2], segment[3])
                self.assertGreater(segment[6], segment[5])
            for previous, following in zip(segments, segments[1:]):
                self.assertEqual(previous[3], following[2])
                self.assertGreater(following[5], previous[6])
            journeys.setdefault(offer_id, {})[direction] = segments
        for journey in journeys.values():
            outbound, returning = journey["outbound"], journey["return"]
            self.assertEqual(outbound[-1][3], returning[0][2])
            self.assertEqual(outbound[0][2], returning[-1][3])
            self.assertGreater(returning[0][5], outbound[-1][6])

    def test_one_way_and_mixed_offers(self):
        one_way = self.generate(round_trip_ratio=0)
        self.assertEqual(len(one_way.itineraries), 100)
        self.assertTrue(all(direction == "outbound" for _, direction in one_way.itineraries))
        mixed = self.generate()
        self.assertGreater(len(mixed.itineraries), 100)
        self.assertLess(len(mixed.itineraries), 200)
        self.assertTrue(any(row[7] == 2 for row in mixed.segments))

    def test_invalid_inputs_write_nothing(self):
        for kwargs in (
            {"count": -1}, {"round_trip_ratio": 1.1},
            {"start_date": datetime(2026, 10, 4)},
        ):
            cursor = RecordingCursor()
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_flights(cursor, **kwargs)
            self.assertEqual(cursor.offers, [])


if __name__ == "__main__":
    unittest.main()
