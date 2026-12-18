from decimal import Decimal
import contextlib
import os
import unittest
from unittest.mock import patch

from services.hnsw import HNSW_SQL, search_hnsw_with_connection, validate_query_vector


QUERY_VECTOR = [1.0] + [0.0] * 383


class HNSWValidationTests(unittest.TestCase):
    def test_rejects_bad_dimension_nonfinite_and_zero_vectors(self):
        for vector in ([1.0], [0.0] * 384, [float("nan")] * 384, [float("inf")] * 384):
            with self.subTest(vector=vector[:2]), self.assertRaises(ValueError):
                validate_query_vector(vector)

    def test_normalizes_vector_and_empty_departures_need_no_connection(self):
        self.assertEqual(validate_query_vector([2.0] + [0.0] * 383), validate_query_vector(QUERY_VECTOR))
        self.assertEqual(search_hnsw_with_connection(
            None, QUERY_VECTOR, departure_codes=[], max_price=Decimal("100"),
        ), [])

    def test_invalid_limit_and_departure_codes(self):
        with self.assertRaises(ValueError):
            search_hnsw_with_connection(None, QUERY_VECTOR, departure_codes=["ATH"], max_price=100, limit=0)
        with self.assertRaises(ValueError):
            search_hnsw_with_connection(None, QUERY_VECTOR, departure_codes=["bad code"], max_price=100)


@unittest.skipUnless(os.getenv("FLIGHT_TEST_DATABASE_URL"), "Set FLIGHT_TEST_DATABASE_URL for PostgreSQL checks")
class HNSWDatabaseTests(unittest.TestCase):
    def setUp(self):
        import test_seed_database

        test_seed_database.SeedDatabaseTests.setUp(self)
        self.cursor.execute(
            "INSERT INTO destinations (city, country, airport_id, description) "
            "SELECT 'London', 'United Kingdom', id, 'Museums' FROM airports WHERE iata_code = 'LHR'"
        )
        self.create_offer = lambda price, route: test_seed_database.SeedDatabaseTests.create_search_offer(self, price, route)
        # Many nearer destinations fail the flight filter. Eligible destinations
        # sit far away in the graph, beyond the initial ANN candidate batch.
        for number in range(120):
            code = "Z" + chr(65 + number // 26) + chr(65 + number % 26)
            self.cursor.execute(
                "INSERT INTO airports (iata_code, name, city, country) VALUES (%s, 'Test', 'Test', 'Test') RETURNING id",
                (code,),
            )
            airport_id = self.cursor.fetchone()[0]
            vector = "[1," + str((number + 1) / 1000) + "," + ",".join(["0"] * 382) + "]"
            self.cursor.execute(
                "INSERT INTO destinations (city, country, airport_id, description, embedding) VALUES ('Test', 'Test', %s, 'Test', %s::vector)",
                (airport_id, vector),
            )
        for code, values in (("LHR", [0, 1]), ("FCO", [-0.1, 1]), ("CDG", [1, 0])):
            vector = "[" + ",".join(str(value) for value in values + [0] * 382) + "]"
            self.cursor.execute(
                "UPDATE destinations SET embedding = %s::vector WHERE airport_id = (SELECT id FROM airports WHERE iata_code = %s)",
                (vector, code),
            )
        self.create_offer(90, ["ATH", "IST", "LHR"])
        self.create_offer(100, ["ATH", "FCO"])
        self.create_offer(200, ["ATH", "CDG"])
        self.create_offer(10, ["LHR", "CDG"])
        self.cursor.execute("ANALYZE destinations")
        # Force ANN in the test so a cheap exact scan cannot conceal query issues.
        self.cursor.execute("SET LOCAL enable_seqscan = off")

    def search(self, **kwargs):
        return search_hnsw_with_connection(
            self.connection, QUERY_VECTOR, departure_codes=["ATH"], max_price=100, **kwargs,
        )

    def test_plan_uses_hnsw_and_filters_are_applied_before_limit(self):
        vector = validate_query_vector(QUERY_VECTOR)
        self.cursor.execute("EXPLAIN " + HNSW_SQL, (vector, ["ATH"], Decimal("100"), vector, 2))
        plan = "\n".join(row[0] for row in self.cursor.fetchall())
        self.assertIn("idx_destinations_embedding", plan)
        results = self.search(limit=2)
        self.assertEqual([match.airport_code for match in results], ["LHR", "FCO"])
        self.assertLessEqual(results[0].distance, results[1].distance)
        self.assertAlmostEqual(results[0].score, 1 - results[0].distance)

    def test_iterative_scan_recovers_far_eligible_candidates_and_restores_settings(self):
        self.cursor.execute("SET LOCAL hnsw.iterative_scan = off")
        self.cursor.execute("SET LOCAL hnsw.ef_search = 1")
        # Make fallback fail so it cannot mask iterative-scan behavior.
        from services import hnsw
        with patch.object(hnsw, "EXACT_SQL", "SELECT 1 / 0"):
            results = self.search(limit=2)
        self.assertEqual(len(results), 2)
        self.cursor.execute("SHOW hnsw.iterative_scan")
        self.assertEqual(self.cursor.fetchone()[0], "off")
        self.cursor.execute("SHOW hnsw.ef_search")
        self.assertEqual(self.cursor.fetchone()[0], "1")

    def test_exact_fallback_fills_short_ann_result_and_missing_embeddings_stay_excluded(self):
        # Simulate an exhausted ANN scan, while running the exact fallback on
        # PostgreSQL with the real eligibility predicates and route data.
        with patch("services.hnsw.HNSW_SQL", "SELECT NULL WHERE false AND %s::text IS NOT NULL AND %s::text[] IS NOT NULL AND %s::numeric IS NOT NULL AND %s::text IS NOT NULL AND %s::int IS NOT NULL"):
            results = self.search(limit=2)
        self.assertEqual([match.airport_code for match in results], ["LHR", "FCO"])
        self.cursor.execute("UPDATE destinations SET embedding = NULL WHERE city = 'London'")
        self.assertEqual([match.airport_code for match in self.search(limit=2)], ["FCO"])

    def test_no_eligible_flights_returns_empty(self):
        self.assertEqual(search_hnsw_with_connection(
            self.connection, QUERY_VECTOR, departure_codes=["ZZZ"], max_price=100, limit=2,
        ), [])

    def test_updated_index_entries_do_not_hide_eligible_destinations(self):
        # Updates leave old index entries invisible to this transaction until
        # vacuum can reclaim them; iterative scan/fallback must still find matches.
        vector = "[1,0.5," + ",".join(["0"] * 382) + "]"
        self.cursor.execute("UPDATE destinations SET embedding = %s::vector WHERE city = 'Test'", (vector,))
        self.assertEqual([match.airport_code for match in self.search(limit=2)], ["LHR", "FCO"])

    def test_hybrid_fusion_shares_eligibility_and_allows_lexical_only_destinations(self):
        from api.schemas import HybridFlightSearchRequest
        from services.hybrid_search import search_hybrid_destinations

        self.cursor.execute("UPDATE destinations SET description = 'Museums' WHERE city IN ('London', 'Rome', 'Paris')")
        # Rome still has valid flights even when it cannot enter the vector branch.
        self.cursor.execute("UPDATE destinations SET embedding = NULL WHERE city = 'Rome'")
        criteria = HybridFlightSearchRequest(
            departure={"type": "city", "city": "athens"}, max_price=100,
            destination_description="Museums",
        )
        with patch("services.hybrid_search.get_connection", return_value=contextlib.nullcontext(self.connection)), \
                patch("services.hybrid_search.embed_destination_query", return_value=QUERY_VECTOR):
            matches = search_hybrid_destinations(criteria)
        self.assertEqual([match.airport_code for match in matches], ["LHR", "FCO"])
        self.assertIsNotNone(matches[0].bm25_rank)
        self.assertIsNotNone(matches[0].hnsw_rank)
        self.assertIsNotNone(matches[1].bm25_rank)
        self.assertIsNone(matches[1].hnsw_rank)

    def test_hybrid_api_returns_cheapest_offer_per_ranked_destination_with_full_itineraries(self):
        import test_seed_database
        from fastapi.testclient import TestClient
        from api.main import app

        # London ranks first by relevance even though Rome's offer is cheaper.
        cheapest = test_seed_database.SeedDatabaseTests.create_search_offer(
            self, 85, ["ATH", "IST", "LHR"], returning=True,
        )
        self.create_offer(85, ["ATH", "LHR"])
        self.create_offer(50, ["ATH", "FCO"])
        self.create_offer(1, ["CDG", "LHR"])
        self.cursor.execute("UPDATE destinations SET description = 'Museums' WHERE city IN ('London', 'Rome', 'Paris')")
        self.cursor.execute("UPDATE destinations SET embedding = NULL WHERE city = 'Rome'")
        with patch("services.hybrid_search.get_connection", return_value=contextlib.nullcontext(self.connection)), \
                patch("services.hybrid_search.embed_destination_query", return_value=QUERY_VECTOR), \
                TestClient(app) as client:
            response = client.post("/flights/hybrid-search", json={
                "departure": {"type": "city", "city": "athens"}, "max_price": 100,
                "destination_description": "Museums",
            })
        self.assertEqual(response.status_code, 200)
        offers = response.json()["offers"]
        self.assertEqual([offer["price"] for offer in offers], ["85.00", "50.00"])
        self.assertEqual(offers[0]["offer_id"], cheapest)
        self.assertGreater(offers[0]["rrf_score"], offers[1]["rrf_score"])
        self.assertIsNone(offers[1]["hnsw_rank"])
        self.assertEqual([journey["direction"] for journey in offers[0]["itineraries"]], ["outbound", "return"])
        self.assertEqual([len(journey["segments"]) for journey in offers[0]["itineraries"]], [2, 2])

    def test_hybrid_api_no_departure_matches_skips_embedding_model(self):
        from fastapi.testclient import TestClient
        from api.main import app

        with patch("services.hybrid_search.get_connection", return_value=contextlib.nullcontext(self.connection)), \
                patch("services.hybrid_search.embed_destination_query") as embed, TestClient(app) as client:
            response = client.post("/flights/hybrid-search", json={
                "departure": {"type": "city", "city": "Missing"}, "max_price": 100,
                "destination_description": "Museums",
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"offers": []})
        embed.assert_not_called()
