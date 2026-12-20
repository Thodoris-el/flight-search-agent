from decimal import Decimal
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.schemas import FlightSearchRequest
from api.schemas import FlightSearchResponse
from psycopg import OperationalError


class FlightAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        service = patch("api.routes.find_flights", return_value=FlightSearchResponse(offers=[]))
        self.search = service.start()
        self.addCleanup(service.stop)
        self.payload = {
            "departure": {"type": "city", "city": "Athens"},
            "destination": {"type": "airport", "airport_code": "LHR"},
            "max_price": 300,
        }

    def test_all_city_and_airport_combinations_accept_valid_requests(self):
        for departure in (
            {"type": "city", "city": "Athens"},
            {"type": "airport", "airport_code": "ATH"},
        ):
            for destination in (
                {"type": "city", "city": "London"},
                {"type": "airport", "airport_code": "LHR"},
            ):
                with self.subTest(departure=departure, destination=destination):
                    response = self.client.post("/flights/search", json={
                        "departure": departure, "destination": destination, "max_price": 300,
                    })
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), {"offers": []})

    def test_normalizes_locations_and_keeps_decimal_precision(self):
        request = FlightSearchRequest.model_validate({
            "departure": {"type": "city", "city": " Athens "},
            "destination": {"type": "airport", "airport_code": " lhr "},
            "max_price": "299.99",
        })
        self.assertEqual(request.departure.city, "Athens")
        self.assertEqual(request.destination.airport_code, "LHR")
        self.assertEqual(request.max_price, Decimal("299.99"))

    def test_required_criteria(self):
        for field in self.payload:
            with self.subTest(field=field):
                payload = self.payload.copy()
                del payload[field]
                self.assertEqual(self.client.post("/flights/search", json=payload).status_code, 422)

    def test_rejects_invalid_or_ambiguous_locations_and_extra_fields(self):
        for location in (
            {"type": "city", "city": "   "},
            {"type": "airport", "airport_code": "LGAV"},
            {"type": "airport", "airport_code": "A12"},
            {"type": "airport", "airport_code": 123},
            {"city": "Athens"},
            {"type": "city", "city": "Athens", "airport_code": "ATH"},
        ):
            with self.subTest(location=location):
                payload = {**self.payload, "departure": location}
                self.assertEqual(self.client.post("/flights/search", json=payload).status_code, 422)
        response = self.client.post("/flights/search", json={**self.payload, "max_prcie": 300})
        self.assertEqual(response.status_code, 422)

    def test_rejects_invalid_prices_and_accepts_zero(self):
        for price in (-1, "NaN", "Infinity", "10.001", True, None, "100000000.00"):
            with self.subTest(price=price):
                response = self.client.post("/flights/search", json={**self.payload, "max_price": price})
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.post("/flights/search", json={**self.payload, "max_price": 0}).status_code, 200)

    def test_openapi_exposes_agent_contract(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        schema = response.json()
        operation = schema["paths"]["/flights/search"]["post"]
        self.assertEqual(operation["operationId"], "search_flights")
        self.assertTrue(operation["requestBody"]["required"])
        self.assertIn("200", operation["responses"])
        self.assertIn("422", operation["responses"])
        self.assertIn("503", operation["responses"])
        request = schema["components"]["schemas"]["FlightSearchRequest"]
        self.assertEqual(set(request["required"]), {"departure", "destination", "max_price"})
        self.assertFalse(request["additionalProperties"])
        for field in ("departure", "destination"):
            self.assertEqual(request["properties"][field]["discriminator"]["propertyName"], "type")

    def test_database_unavailable_returns_safe_error(self):
        self.search.side_effect = OperationalError("private connection details")
        response = self.client.post("/flights/search", json=self.payload)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Flight database is unavailable."})

    def test_health_check_returns_ok(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
