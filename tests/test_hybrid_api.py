from decimal import Decimal
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.schemas import HybridFlightSearchRequest, HybridFlightSearchResponse
from psycopg import OperationalError


class HybridFlightAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        service = patch("api.routes.find_hybrid_flights", return_value=HybridFlightSearchResponse(offers=[]))
        self.search = service.start()
        self.addCleanup(service.stop)
        self.payload = {
            "departure": {"type": "airport", "airport_code": "ATH"},
            "max_price": 300,
            "destination_description": "Warm weather, beaches and historic towns",
        }

    def test_city_and_airport_requests_use_hybrid_service(self):
        with patch("api.routes.find_flights") as strict_search:
            for departure in (
                {"type": "airport", "airport_code": " ath "},
                {"type": "city", "city": " Athens "},
            ):
                response = self.client.post("/flights/hybrid-search", json={**self.payload, "departure": departure})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"offers": []})
                self.assertIsInstance(self.search.call_args.args[0], HybridFlightSearchRequest)
            strict_search.assert_not_called()

    def test_normalizes_description_location_and_price(self):
        request = HybridFlightSearchRequest.model_validate({
            **self.payload, "max_price": "299.99",
            "departure": {"type": "airport", "airport_code": " ath "},
            "destination_description": "  Beaches and nightlife  ",
        })
        self.assertEqual(request.departure.airport_code, "ATH")
        self.assertEqual(request.destination_description, "Beaches and nightlife")
        self.assertEqual(request.max_price, Decimal("299.99"))

    def test_required_fields_and_extra_fields(self):
        for field in self.payload:
            with self.subTest(field=field):
                payload = self.payload.copy()
                del payload[field]
                self.assertEqual(self.client.post("/flights/hybrid-search", json=payload).status_code, 422)
        self.assertEqual(self.client.post("/flights/hybrid-search", json={
            **self.payload, "destination": {"type": "city", "city": "London"},
        }).status_code, 422)

    def test_invalid_descriptions_prices_and_departures(self):
        invalid = [
            ("destination_description", value) for value in ("", "   ", None, 123, "a" * 2001)
        ] + [("max_price", value) for value in (-1, "NaN", "Infinity", "10.001", True)] + [
            ("departure", value) for value in (
                {"type": "city", "city": "  "},
                {"type": "airport", "airport_code": "LGAV"},
                {"type": "airport", "airport_code": "A12"},
                {"city": "Athens"},
            )
        ]
        for field, value in invalid:
            with self.subTest(field=field, value=value):
                response = self.client.post("/flights/hybrid-search", json={**self.payload, field: value})
                self.assertEqual(response.status_code, 422)
        for value in ("a", "a" * 2000):
            self.assertEqual(self.client.post("/flights/hybrid-search", json={
                **self.payload, "destination_description": value, "max_price": 0,
            }).status_code, 200)

    def test_openapi_exposes_hybrid_contract(self):
        schema = self.client.get("/openapi.json").json()
        operation = schema["paths"]["/flights/hybrid-search"]["post"]
        self.assertEqual(operation["operationId"], "hybrid_search_flights")
        self.assertEqual(set(operation["responses"]), {"200", "422", "503"})
        request = schema["components"]["schemas"]["HybridFlightSearchRequest"]
        self.assertEqual(set(request["required"]), {"departure", "max_price", "destination_description"})
        self.assertFalse(request["additionalProperties"])
        self.assertEqual(request["properties"]["departure"]["discriminator"]["propertyName"], "type")
        self.assertEqual(request["properties"]["destination_description"]["maxLength"], 2000)
        response = schema["components"]["schemas"]["HybridFlightSearchResponse"]
        self.assertEqual(response["properties"]["offers"]["maxItems"], 10)

    def test_database_failure_returns_safe_error(self):
        self.search.side_effect = OperationalError("private connection details")
        response = self.client.post("/flights/hybrid-search", json=self.payload)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Flight database is unavailable."})


if __name__ == "__main__":
    unittest.main()
