import contextlib
import io
import unittest
from unittest.mock import MagicMock, patch

from scripts.bootstrap import bootstrap, is_truthy


class BootstrapTests(unittest.TestCase):
    def make_connection(self, *, is_seeded: bool, needs_embeddings: bool):
        connection = MagicMock()
        connection.__enter__.return_value = connection
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [(is_seeded,), (needs_embeddings,)]
        return connection, cursor

    def test_is_truthy_parsing(self):
        for value in ("1", "true", "TRUE", " yes ", "On"):
            with self.subTest(value=value):
                self.assertTrue(is_truthy(value))
        for value in (None, "", "0", "false", "no", "off"):
            with self.subTest(value=value):
                self.assertFalse(is_truthy(value))

    def test_fresh_empty_db_seeds_embeds_and_ingests_policies(self):
        connection, cursor = self.make_connection(is_seeded=False, needs_embeddings=True)
        with patch("scripts.bootstrap.get_connection", return_value=connection), \
                patch("scripts.bootstrap.seed_airports") as seed_airports, \
                patch("scripts.bootstrap.seed_airlines") as seed_airlines, \
                patch("scripts.bootstrap.seed_destinations") as seed_destinations, \
                patch("scripts.bootstrap.clear_generated_flights") as clear_flights, \
                patch("scripts.bootstrap.generate_flights") as gen_flights, \
                patch("scripts.bootstrap.generate_embeddings") as gen_embeddings, \
                patch("scripts.bootstrap.load_policy_documents", return_value=["doc"]) as load_docs, \
                patch("scripts.bootstrap.ingest_policy_files", return_value={"ingested": 1, "skipped": 0, "chunks_written": 6, "deleted": 0}) as ingest_docs:
            result = bootstrap(count=25, seed=7, round_trip_ratio=0.25)

        self.assertEqual(result, {"seeded": True, "embedded": True, "policies_ingested": True})
        seed_airports.assert_called_once_with(cursor)
        seed_airlines.assert_called_once_with(cursor)
        seed_destinations.assert_called_once_with(cursor)
        clear_flights.assert_called_once_with(cursor)
        gen_flights.assert_called_once_with(cursor, count=25, seed=7, round_trip_ratio=0.25)
        connection.commit.assert_called_once()
        gen_embeddings.assert_called_once_with()
        load_docs.assert_called_once()
        ingest_docs.assert_called_once_with(connection, ["doc"], force=False, prune=True)

    def test_seeded_and_embedded_db_skips_all_when_policies_current(self):
        connection, _ = self.make_connection(is_seeded=True, needs_embeddings=False)
        with patch("scripts.bootstrap.get_connection", return_value=connection), \
                patch("scripts.bootstrap.seed_airports") as seed_airports, \
                patch("scripts.bootstrap.generate_flights") as gen_flights, \
                patch("scripts.bootstrap.generate_embeddings") as gen_embeddings, \
                patch("scripts.bootstrap.load_policy_documents", return_value=["doc"]), \
                patch("scripts.bootstrap.ingest_policy_files", return_value={"ingested": 0, "skipped": 1, "chunks_written": 0, "deleted": 0}) as ingest_docs, \
                contextlib.redirect_stdout(io.StringIO()):
            result = bootstrap()

        self.assertEqual(result, {"seeded": False, "embedded": False, "policies_ingested": False})
        seed_airports.assert_not_called()
        gen_flights.assert_not_called()
        connection.commit.assert_not_called()
        gen_embeddings.assert_not_called()
        ingest_docs.assert_called_once_with(connection, ["doc"], force=False, prune=True)

    def test_seeded_db_with_missing_embeddings_only_embeds(self):
        connection, _ = self.make_connection(is_seeded=True, needs_embeddings=True)
        with patch("scripts.bootstrap.get_connection", return_value=connection), \
                patch("scripts.bootstrap.seed_airports") as seed_airports, \
                patch("scripts.bootstrap.generate_flights") as gen_flights, \
                patch("scripts.bootstrap.generate_embeddings") as gen_embeddings, \
                patch("scripts.bootstrap.load_policy_documents", return_value=[]), \
                patch("scripts.bootstrap.ingest_policy_files", return_value={"ingested": 0, "skipped": 0, "chunks_written": 0, "deleted": 0}), \
                contextlib.redirect_stdout(io.StringIO()):
            result = bootstrap()

        self.assertEqual(result, {"seeded": False, "embedded": True, "policies_ingested": False})
        seed_airports.assert_not_called()
        gen_flights.assert_not_called()
        connection.commit.assert_not_called()
        gen_embeddings.assert_called_once_with()

    def test_force_runs_all_even_when_seeded_and_embedded(self):
        connection, cursor = self.make_connection(is_seeded=True, needs_embeddings=False)
        with patch("scripts.bootstrap.get_connection", return_value=connection), \
                patch("scripts.bootstrap.seed_airports") as seed_airports, \
                patch("scripts.bootstrap.seed_airlines") as seed_airlines, \
                patch("scripts.bootstrap.seed_destinations") as seed_destinations, \
                patch("scripts.bootstrap.clear_generated_flights") as clear_flights, \
                patch("scripts.bootstrap.generate_flights") as gen_flights, \
                patch("scripts.bootstrap.generate_embeddings") as gen_embeddings, \
                patch("scripts.bootstrap.load_policy_documents", return_value=["doc"]), \
                patch("scripts.bootstrap.ingest_policy_files", return_value={"ingested": 1, "skipped": 0, "chunks_written": 6, "deleted": 0}) as ingest_docs:
            result = bootstrap(force=True)

        self.assertEqual(result, {"seeded": True, "embedded": True, "policies_ingested": True})
        seed_airports.assert_called_once_with(cursor)
        seed_airlines.assert_called_once_with(cursor)
        seed_destinations.assert_called_once_with(cursor)
        clear_flights.assert_called_once_with(cursor)
        gen_flights.assert_called_once()
        connection.commit.assert_called_once()
        gen_embeddings.assert_called_once_with()
        ingest_docs.assert_called_once_with(connection, ["doc"], force=True, prune=True)


if __name__ == "__main__":
    unittest.main()
