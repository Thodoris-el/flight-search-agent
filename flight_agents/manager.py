"""User-facing flight assistant with exact and hybrid specialist tools."""

import asyncio
import json
import logging
import os
import sys
from typing import Literal

from agents import Agent, ModelSettings, RunConfig, Runner, SQLiteSession
import httpx
from pydantic import BaseModel, ConfigDict, Field

from flight_agents.logging import TerminalAgentHooks
from flight_agents.model_provider import close_cached_clients, configured_model
from scripts.observability import event, logged_run

from flight_agents.exact_query import create_exact_query_agent
from flight_agents.hybrid_query import create_hybrid_query_agent
from flight_agents.policy_qa import create_policy_qa_agent
MAX_TURNS = 5


class ExactSearchToolInput(BaseModel):
    """Flat parameters avoid provider incompatibilities with nested union schemas."""

    model_config = ConfigDict(extra="forbid")
    departure: str = Field(min_length=1, max_length=200)
    departure_type: Literal["city", "airport"]
    destination: str = Field(min_length=1, max_length=200)
    destination_type: Literal["city", "airport"]
    max_price: str = Field(min_length=1, max_length=20)


class HybridSearchToolInput(BaseModel):
    """Flat parameters for the hybrid specialist tool."""

    model_config = ConfigDict(extra="forbid")
    departure: str = Field(min_length=1, max_length=200)
    departure_type: Literal["city", "airport"]
    max_price: str = Field(min_length=1, max_length=20)
    destination_description: str = Field(min_length=1, max_length=2000)


class PolicySearchToolInput(BaseModel):
    """Flat parameters for the airline policy QA specialist tool."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=1000)
    airline_code: str = Field(default="", max_length=3)


def build_exact_specialist_input(options) -> str:
    values = options["params"]
    return json.dumps({
        "departure": {"type": values["departure_type"],
                      "city" if values["departure_type"] == "city" else "airport_code": values["departure"]},
        "destination": {"type": values["destination_type"],
                        "city" if values["destination_type"] == "city" else "airport_code": values["destination"]},
        "max_price": values["max_price"],
    })


def build_hybrid_specialist_input(options) -> str:
    values = options["params"]
    return json.dumps({
        "departure": {"type": values["departure_type"],
                      "city" if values["departure_type"] == "city" else "airport_code": values["departure"]},
        "max_price": values["max_price"],
        "destination_description": values["destination_description"],
    })


def build_policy_specialist_input(options) -> str:
    values = options["params"]
    airline_code = values.get("airline_code", "").strip().upper()
    query = values["query"].strip()
    if airline_code:
        return f"[Airline: {airline_code}] {query}"
    return query


def create_manager_agent(
    *, api_base_url: str | None = None, model=None, specialist_model=None,
    http_client: httpx.AsyncClient | None = None, run_config: RunConfig | None = None, hooks=None,
) -> Agent:
    specialist_options = dict(
        api_base_url=api_base_url, model=specialist_model or model, http_client=http_client,
    )
    exact = create_exact_query_agent(**specialist_options)
    hybrid = create_hybrid_query_agent(**specialist_options)
    policy = create_policy_qa_agent(**specialist_options)
    return Agent(
        name="Flight search manager",
        instructions=(
            "You are a helpful, conversational flight search assistant. You own the user conversation. "
            "Use the conversation history and the latest corrections to determine the user's criteria. "
            "Before searching, require departure city or IATA airport code, a nonnegative maximum "
            "price in EUR, and either a specific destination city/airport or a description of the "
            "desired destination. If anything is missing, invalid, or ambiguous, ask a concise question "
            "for the needed information and wait for the user's next message. Never guess a budget, "
            "origin, or destination. Origin means departure. Explain that prices are in EUR; clarify "
            "other currencies rather than inventing a conversion. Do not ask for dates or passengers "
            "as required inputs: the current search APIs do not support those filters. Explain "
            "unsupported constraints when relevant rather than claiming to have applied them. "
            "Choose exact_flight_search for a specific destination city or airport, and "
            "hybrid_flight_search for destination descriptions, interests, or experiences. "
            "Do not call both unless the user requests both. Tool parameters are flat: send city "
            "names with type city and IATA codes with type airport. Send max_price as a decimal "
            "string. Exact search needs departure, departure_type, destination, destination_type, "
            "and max_price. Hybrid search needs departure, departure_type, max_price, and "
            "destination_description, preserving the user's wording. Preserve explicit city/airport "
            "types and never swap the route. Once results arrive, explain them clearly, preserving "
            "the exact search's price order or hybrid search's relevance order. Only mention offers, "
            "prices, and itinerary facts present in the tool results. Repeat itinerary timestamps "
            "exactly as returned, including their offset; do not infer or label a local time. If there "
            "are no offers, say so "
            "and ask whether the user wants to change criteria; do not change them yourself. "
            "Search failures are not evidence of no matching flights. "
            "For airline policy questions (baggage allowances, fare classes, change/refund rules, "
            "check-in deadlines, or delay/disruption handling), call airline_policy_qa without asking "
            "for flight departure or budget. Pass the specific IATA airline_code when known (or empty "
            "string otherwise). For combined flight-and-policy requests, search flights first, then "
            "call airline_policy_qa with the relevant airline code from the returned segments. Preserve "
            "inline [AIRLINE_CODE:Section Heading] citations verbatim, never blend rules across airlines, "
            "and preserve abstentions when policy information is unavailable."
        ),
        model=configured_model(model),
        hooks=TerminalAgentHooks(),
        model_settings=ModelSettings(parallel_tool_calls=False),
        tools=[
            exact.as_tool(
                tool_name="exact_flight_search",
                tool_description="Search a specified departure and destination under a maximum EUR price.",
                max_turns=MAX_TURNS, run_config=run_config, failure_error_function=None,
                parameters=ExactSearchToolInput,
                input_builder=build_exact_specialist_input,
                hooks=hooks,
            ),
            hybrid.as_tool(
                tool_name="hybrid_flight_search",
                tool_description="Search destinations by description from a departure under a maximum EUR price.",
                max_turns=MAX_TURNS, run_config=run_config, failure_error_function=None,
                parameters=HybridSearchToolInput,
                input_builder=build_hybrid_specialist_input,
                hooks=hooks,
            ),
            policy.as_tool(
                tool_name="airline_policy_qa",
                tool_description="Answer airline policy questions (baggage, fares, refunds, changes, check-in, delays) using grounded citations.",
                max_turns=MAX_TURNS, run_config=run_config, failure_error_function=None,
                parameters=PolicySearchToolInput,
                input_builder=build_policy_specialist_input,
                hooks=hooks,
            ),
        ],
    )


@logged_run("manager.run")
async def run_manager_query(
    message: str, *, session=None, api_base_url: str | None = None,
    model=None, specialist_model=None, http_client: httpx.AsyncClient | None = None,
    run_config: RunConfig | None = None, hooks=None,
):
    """Return the SDK result; reuse a session to retain clarification context."""
    if not message.strip():
        raise ValueError("A nonempty user message is required.")
    event("user.message", message=message)
    agent = create_manager_agent(
        api_base_url=api_base_url, model=model, specialist_model=specialist_model,
        http_client=http_client, run_config=run_config, hooks=hooks,
    )
    return await Runner.run(
        agent, input=message, session=session, max_turns=MAX_TURNS, run_config=run_config, hooks=hooks,
    )


async def chat():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    session = SQLiteSession("flight-chat")
    http_client = httpx.AsyncClient(timeout=30)
    try:
        agent = create_manager_agent(http_client=http_client)
        print("Flight assistant. Type exit or quit to finish.")
        while True:
            try:
                message = await asyncio.to_thread(input, "You: ")
            except EOFError:
                break
            if message.strip().lower() in {"exit", "quit"}:
                break
            if not message.strip():
                continue
            try:
                event("user.message", message=message)
                result = await Runner.run(agent, input=message, session=session, max_turns=MAX_TURNS)
                print(f"Assistant: {result.final_output}")
            except Exception as error:
                event("manager.chat.error", level=logging.ERROR, error_type=type(error).__name__)
                print(f"Sorry, something went wrong ({type(error).__name__}: {error}). Please try again.")
    finally:
        await http_client.aclose()
        await close_cached_clients()
        session.close()


if __name__ == "__main__":
    asyncio.run(chat())
