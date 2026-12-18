import unittest
from unittest.mock import MagicMock, patch

from api.schemas import AirportLocation, CityLocation
from services.hybrid_search import resolve_departure_airport_codes


class HybridDepartureTests(unittest.TestCase):
    def test_explicit_code_needs_no_database_connection(self):
        with patch("services.hybrid_search.get_connection") as connect:
            result = resolve_departure_airport_codes(
                AirportLocation(type="airport", airport_code=" ath "),
            )
        self.assertEqual(result, ["ATH"])
        connect.assert_not_called()

    def test_city_resolves_multiple_airports(self):
        connection = MagicMock()
        cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = [{"iata_code": "LGW"}, {"iata_code": "LHR"}]
        with patch("services.hybrid_search.get_connection", return_value=connection):
            result = resolve_departure_airport_codes(CityLocation(type="city", city=" London "))
        self.assertEqual(result, ["LGW", "LHR"])

    def test_unknown_city_resolves_to_empty_list(self):
        connection = MagicMock()
        cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = []
        with patch("services.hybrid_search.get_connection", return_value=connection):
            result = resolve_departure_airport_codes(CityLocation(type="city", city="Missing"))
        self.assertEqual(result, [])

    def test_city_lookup_queries_both_airports_and_destinations(self):
        connection = MagicMock()
        cursor = connection.__enter__.return_value.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = [{"iata_code": "MLA"}]
        with patch("services.hybrid_search.get_connection", return_value=connection):
            result = resolve_departure_airport_codes(CityLocation(type="city", city="Malta"))
        self.assertEqual(result, ["MLA"])
        sql, params = cursor.execute.call_args.args
        self.assertIn("FROM airports", sql)
        self.assertIn("FROM destinations", sql)
        self.assertEqual(params, ("Malta", "Malta"))

    def test_db_connection_defaults_to_ipv4_loopback(self):
        from scripts import db

        with patch.dict("os.environ", {}, clear=True), patch("scripts.db.psycopg.connect") as connect:
            db.get_connection()
        self.assertEqual(connect.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(connect.call_args.kwargs["connect_timeout"], 5)


if __name__ == "__main__":
    unittest.main()
