import json
import unittest

from agents import RunConfig
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
import httpx
from openai.types.responses import ResponseFunctionToolCall

from api.schemas import FlightSearchRequest
from flight_agents.exact_query import ExactSearchError, call_exact_search_api, create_exact_query_agent, run_exact_query


RESPONSE = {"offers": [{
    "offer_id": 42, "price": "120.50", "currency": "EUR", "cabin": "economy",
    "available_seats": 3, "refundable": False, "checked_baggage": True,
    "itineraries": [{"direction": "outbound", "segments": [{
        "origin": {"airport_code": "ATH", "city": "Athens"},
        "destination": {"airport_code": "LHR", "city": "London"},
        "airline_code": "A3", "flight_number": "A3100", "segment_order": 1,
        "departure_time": "2026-11-01T10:00:00Z", "arrival_time": "2026-11-01T14:00:00Z",
    }]}],
}]}


class ToolCallingModel(Model):
    """Exercise the real SDK runner without calling OpenAI."""
    def __init__(self):
        self.calls = 0

    async def get_response(self, *args, **kwargs):
        self.calls += 1
        return ModelResponse(output=[ResponseFunctionToolCall(
            type="function_call", id="fc_test", call_id="call_test", name="search_exact_flights",
            arguments=json.dumps({
                "departure": "Athens", "departure_type": "city",
                "destination": "lhr", "destination_type": "airport", "max_price": "300.00",
            }),
        )], usage=Usage(requests=1), response_id="test_response")

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError
        yield


class ExactAgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.criteria = FlightSearchRequest(
            departure={"type": "city", "city": "Athens"},
            destination={"type": "airport", "airport_code": "LHR"}, max_price="300.00",
        )

    async def test_sdk_runner_calls_endpoint_and_returns_results_without_second_model_turn(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json=RESPONSE)

        model = ToolCallingModel()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await run_exact_query(
                self.criteria, model=model, api_base_url="http://flight-api", http_client=client,
                run_config=RunConfig(tracing_disabled=True),
            )
        self.assertEqual(model.calls, 1)
        self.assertEqual(len(requests), 1)
        self.assertEqual(str(requests[0].url), "http://flight-api/flights/search")
        self.assertEqual(requests[0].method, "POST")
        self.assertEqual(json.loads(requests[0].content), self.criteria.model_dump(mode="json"))
        self.assertEqual(result.offers[0].offer_id, 42)
        self.assertEqual(str(result.offers[0].price), "120.50")
        self.assertEqual(result.offers[0].itineraries[0].segments[0].destination.airport_code, "LHR")

    async def test_empty_api_result_is_returned(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"offers": []}))) as client:
            result = await call_exact_search_api(self.criteria, api_base_url="http://flight-api", http_client=client)
        self.assertEqual(result.offers, [])

    async def test_api_failures_are_not_reported_as_empty_results(self):
        for status in (422, 503):
            with self.subTest(status=status):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(status, json={"detail": "Error"}))) as client:
                    with self.assertRaisesRegex(ExactSearchError, str(status)):
                        await call_exact_search_api(self.criteria, api_base_url="http://flight-api", http_client=client)

    async def test_invalid_response_is_rejected(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"unexpected": []}))) as client:
            with self.assertRaisesRegex(ExactSearchError, "invalid response"):
                await call_exact_search_api(self.criteria, api_base_url="http://flight-api", http_client=client)

    async def test_timeout_is_reported(self):
        def handler(request):
            raise httpx.ReadTimeout("private server details", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaisesRegex(ExactSearchError, "could not be reached"):
                await call_exact_search_api(self.criteria, api_base_url="http://flight-api", http_client=client)

    def test_tool_schema_and_agent_configuration(self):
        agent = create_exact_query_agent(model="configured-model")
        self.assertEqual(agent.model, "configured-model")
        self.assertEqual(agent.tool_use_behavior, "stop_on_first_tool")
        self.assertEqual(agent.model_settings.tool_choice, "required")
        tool = agent.tools[0]
        self.assertEqual(tool.name, "search_exact_flights")
        self.assertFalse(tool.params_json_schema["additionalProperties"])
        self.assertEqual(set(tool.params_json_schema["required"]), {
            "departure", "departure_type", "destination", "destination_type", "max_price",
        })

    def test_cli_reconfigures_stdout_for_utf8(self):
        from unittest.mock import AsyncMock, MagicMock, patch
        from api.schemas import FlightSearchResponse
        from flight_agents import exact_query

        fake_stdout = MagicMock()
        with patch("sys.stdout", fake_stdout), \
                patch("sys.argv", [
                    "exact_query", "--departure", "Athens", "--departure-type", "city",
                    "--destination", "Malta", "--destination-type", "city", "--max-price", "300",
                ]), \
                patch.object(exact_query, "run_exact_query", AsyncMock(return_value=FlightSearchResponse(offers=[]))):
            exact_query.main()
        fake_stdout.reconfigure.assert_called_once_with(encoding="utf-8", errors="replace")
