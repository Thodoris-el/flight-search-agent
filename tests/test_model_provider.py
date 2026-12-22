import unittest
from unittest.mock import AsyncMock, patch

from agents import OpenAIChatCompletionsModel

from flight_agents import model_provider
from flight_agents.model_provider import GROQ_BASE_URL, close_cached_clients, configured_model


class ModelProviderTests(unittest.TestCase):
    def tearDown(self):
        model_provider._GROQ_CLIENTS.clear()

    def test_explicit_model_is_preserved(self):
        supplied = object()
        self.assertIs(configured_model(supplied), supplied)

    def test_groq_model_uses_compatible_client(self):
        with patch.dict("os.environ", {
            "LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key", "LLM_MODEL": "openai/gpt-oss-20b",
        }, clear=True):
            model = configured_model()
        self.assertIsInstance(model, OpenAIChatCompletionsModel)
        self.assertEqual(model.model, "openai/gpt-oss-20b")
        self.assertEqual(str(model._client.base_url).rstrip("/"), GROQ_BASE_URL)

    def test_groq_client_is_cached_and_closed(self):
        import asyncio

        with patch.dict("os.environ", {
            "LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key", "LLM_MODEL": "openai/gpt-oss-20b",
        }, clear=True), patch("flight_agents.model_provider.load_dotenv"):
            first = configured_model()
            second = configured_model()
        self.assertIs(first._client, second._client)

        close_mock = AsyncMock()
        first._client.close = close_mock
        asyncio.run(close_cached_clients())
        close_mock.assert_awaited_once()
        self.assertEqual(len(model_provider._GROQ_CLIENTS), 0)

    def test_groq_key_is_required(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "groq"}, clear=True), \
                patch("flight_agents.model_provider.load_dotenv"):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                configured_model()

    def test_groq_empty_model_falls_back_to_default(self):
        with patch.dict("os.environ", {
            "LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key", "LLM_MODEL": "",
        }, clear=True), patch("flight_agents.model_provider.load_dotenv"):
            model = configured_model()
        self.assertIsInstance(model, OpenAIChatCompletionsModel)
        self.assertEqual(model.model, "openai/gpt-oss-20b")

    def test_openai_remains_available_and_reenables_tracing(self):
        with patch("flight_agents.model_provider.set_tracing_disabled") as set_tracing:
            with patch.dict("os.environ", {
                "LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key", "LLM_MODEL": "openai/gpt-oss-20b",
            }, clear=True), patch("flight_agents.model_provider.load_dotenv"):
                configured_model()
            with patch.dict("os.environ", {"LLM_PROVIDER": "openai", "LLM_MODEL": "gpt-5"}, clear=True), \
                    patch("flight_agents.model_provider.load_dotenv"):
                self.assertEqual(configured_model(), "gpt-5")
        self.assertEqual([call.args[0] for call in set_tracing.call_args_list], [True, False])
