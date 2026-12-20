import unittest
from unittest.mock import patch

from agents import OpenAIChatCompletionsModel

from flight_agents.model_provider import GROQ_BASE_URL, configured_model


class ModelProviderTests(unittest.TestCase):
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

    def test_openai_remains_available(self):
        with patch.dict("os.environ", {"LLM_PROVIDER": "openai", "LLM_MODEL": "gpt-5"}, clear=True):
            self.assertEqual(configured_model(), "gpt-5")
