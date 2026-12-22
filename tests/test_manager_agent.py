import json
import unittest

from agents import MaxTurnsExceeded, RunConfig, SQLiteSession
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
import httpx
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from flight_agents.manager import run_manager_query
from test_exact_agent import RESPONSE


class ScriptedModel(Model):
    def __init__(self, outputs, repeat=False):
        self.outputs = outputs
        self.repeat = repeat
        self.calls = 0
        self.inputs = []

    async def get_response(self, *args, **kwargs):
        self.inputs.append(kwargs.get('input', args[1] if len(args) > 1 else None))
        index = min(self.calls, len(self.outputs) - 1) if self.repeat else self.calls
        self.calls += 1
        return ModelResponse(output=[self.outputs[index]], usage=Usage(requests=1), response_id=None)

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError
        yield


def message(text):
    return ResponseOutputMessage(id='msg_test', type='message', role='assistant', status='completed',
        content=[ResponseOutputText(type='output_text', text=text, annotations=[])])


def call(name, arguments):
    return ResponseFunctionToolCall(type='function_call', id='fc_test', call_id='call_test',
        name=name, arguments=json.dumps(arguments))


class ManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_routes_to_each_real_specialist_and_endpoint(self):
        for hybrid in (False, True):
            with self.subTest(hybrid=hybrid):
                criteria = {'departure': {'type': 'city', 'city': 'Athens'}, 'max_price': '300.00'}
                arguments = {'departure': 'Athens', 'departure_type': 'city', 'max_price': '300.00'}
                if hybrid:
                    criteria['destination_description'] = 'Sunny beaches'
                    arguments['destination_description'] = 'Sunny beaches'
                else:
                    criteria['destination'] = {'type': 'airport', 'airport_code': 'LHR'}
                    arguments.update(destination='LHR', destination_type='airport')
                manager = ScriptedModel([call('hybrid_flight_search' if hybrid else 'exact_flight_search',
                    arguments), message('Here are the results.')])
                specialist = ScriptedModel([call('search_hybrid_flights' if hybrid else 'search_exact_flights', arguments)])
                requests = []
                response = json.loads(json.dumps(RESPONSE))
                if hybrid:
                    response['offers'][0].update(destination_id=7, rrf_score=0.03, bm25_rank=1, hnsw_rank=2)
                def handler(request):
                    requests.append(request)
                    return httpx.Response(200, json=response)
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    with self.assertLogs('flight_search', level='INFO') as captured:
                        result = await run_manager_query('Search flights', model=manager, specialist_model=specialist,
                            http_client=client, api_base_url='http://flight-api', run_config=RunConfig(tracing_disabled=True))
                logs = '\n'.join(captured.output)
                self.assertIn('tool.start', logs)
                self.assertIn('hybrid_flight_search' if hybrid else 'exact_flight_search', logs)
                self.assertIn('/flights/hybrid-search' if hybrid else '/flights/search', logs)
                self.assertIn('api.results', logs)
                self.assertIn('manager.run.complete', logs)
                self.assertEqual(result.final_output, 'Here are the results.')
                self.assertEqual(manager.calls, 2)
                self.assertEqual(specialist.calls, 1)
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0].url.path, '/flights/hybrid-search' if hybrid else '/flights/search')
                self.assertEqual(json.loads(requests[0].content), criteria)

    async def test_clarification_returns_without_search_and_remembers_context(self):
        model = ScriptedModel([message('Where are you departing from and what is your maximum EUR budget?'),
            message('Thanks, where would you like to go?')])
        session = SQLiteSession('test-manager')
        self.addCleanup(session.close)
        def handler(request):
            self.fail('Clarification should not call the API')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            first = await run_manager_query('Find flights', model=model, session=session, http_client=client,
                run_config=RunConfig(tracing_disabled=True))
            self.assertIn('budget', first.final_output)
            await run_manager_query('From Athens, up to 300 EUR', model=model, session=session, http_client=client,
                run_config=RunConfig(tracing_disabled=True))
        history = json.dumps(model.inputs[1])
        self.assertIn('Find flights', history)
        self.assertIn('maximum EUR budget', history)
        self.assertIn('From Athens', history)

    async def test_five_turn_limit_is_enforced(self):
        model = ScriptedModel([call('exact_flight_search', {
            'departure': 'Athens', 'departure_type': 'city',
            'destination': 'LHR', 'destination_type': 'airport', 'max_price': '300',
        })], repeat=True)
        specialist = ScriptedModel([call('search_exact_flights', {
            'departure': 'Athens', 'departure_type': 'city', 'destination': 'LHR',
            'destination_type': 'airport', 'max_price': '300',
        })], repeat=True)
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'offers': []}))) as client:
            with self.assertRaises(MaxTurnsExceeded):
                await run_manager_query('Search', model=model, specialist_model=specialist, http_client=client,
                    run_config=RunConfig(tracing_disabled=True))
        self.assertEqual(model.calls, 5)

    async def test_blank_message_is_rejected(self):
        with self.assertRaises(ValueError):
            await run_manager_query('   ')

    def test_manager_exposes_direct_criteria_schemas(self):
        from flight_agents.manager import create_manager_agent

        agent = create_manager_agent(model='manager', specialist_model='specialist')
        schemas = {tool.name: tool.params_json_schema for tool in agent.tools}
        self.assertEqual(set(schemas['exact_flight_search']['required']), {
            'departure', 'departure_type', 'destination', 'destination_type', 'max_price',
        })
        self.assertEqual(set(schemas['hybrid_flight_search']['required']), {
            'departure', 'departure_type', 'destination_description', 'max_price',
        })
        self.assertNotIn('input', schemas['exact_flight_search']['properties'])
        self.assertEqual(schemas['exact_flight_search']['properties']['departure']['type'], 'string')

    async def test_chat_recovers_from_turn_error_and_continues(self):
        import contextlib
        import io
        from unittest.mock import AsyncMock, MagicMock, patch
        from flight_agents import manager

        inputs = iter(["first question", "second question", "exit"])
        runner_calls = 0

        async def flaky_runner(*args, **kwargs):
            nonlocal runner_calls
            runner_calls += 1
            if runner_calls == 1:
                raise RuntimeError("transient outage")
            return type("FakeResult", (), {"final_output": "recovered answer"})()

        stdout = io.StringIO()
        with patch("builtins.input", side_effect=lambda _prompt="": next(inputs)), \
                patch.object(manager, "create_manager_agent", return_value=MagicMock()), \
                patch.object(manager.Runner, "run", side_effect=flaky_runner), \
                patch.object(manager, "close_cached_clients", new=AsyncMock()) as close_clients, \
                contextlib.redirect_stdout(stdout):
            await manager.chat()

        output = stdout.getvalue()
        self.assertEqual(runner_calls, 2)
        self.assertIn("transient outage", output)
        self.assertIn("recovered answer", output)
        close_clients.assert_awaited_once()
