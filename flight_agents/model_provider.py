"""Select the language-model provider used by all flight agents."""

import os
from pathlib import Path
import threading

from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from dotenv import load_dotenv
from openai import AsyncOpenAI


GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_GROQ_CLIENTS_LOCK = threading.Lock()
_GROQ_CLIENTS: dict[tuple[str, str], AsyncOpenAI] = {}


def _get_groq_client(api_key: str, base_url: str = GROQ_BASE_URL) -> AsyncOpenAI:
    key = (api_key, base_url)
    with _GROQ_CLIENTS_LOCK:
        client = _GROQ_CLIENTS.get(key)
        if client is None or getattr(client, "is_closed", lambda: False)():
            client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            _GROQ_CLIENTS[key] = client
        return client


async def close_cached_clients() -> None:
    """Close and clear all cached provider HTTP clients."""
    with _GROQ_CLIENTS_LOCK:
        clients = list(_GROQ_CLIENTS.values())
        _GROQ_CLIENTS.clear()
    for client in clients:
        try:
            await client.close()
        except Exception:
            pass


def configured_model(model=None):
    """Return an explicitly supplied model or construct one from project settings."""
    if model is not None:
        return model

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is required when LLM_PROVIDER=groq.")
        # Groq implements the OpenAI-compatible Chat Completions and tool APIs.
        # Disable OpenAI tracing because this run does not have OpenAI credentials.
        set_tracing_disabled(True)
        return OpenAIChatCompletionsModel(
            model=os.getenv("LLM_MODEL") or "openai/gpt-oss-20b",
            openai_client=_get_groq_client(api_key, GROQ_BASE_URL),
        )
    if provider == "openai":
        set_tracing_disabled(False)
        return os.getenv("LLM_MODEL") or os.getenv("OPENAI_AGENT_MODEL") or None
    raise RuntimeError("LLM_PROVIDER must be either 'groq' or 'openai'.")
