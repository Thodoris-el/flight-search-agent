"""Exact-search specialist: one function tool, calling the HTTP endpoint."""

import argparse
import asyncio
import logging
import os
import sys
from time import perf_counter
from pathlib import Path
from typing import Literal

from agents import Agent, ModelSettings, RunConfig, Runner, function_tool
import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from flight_agents.logging import TerminalAgentHooks
from flight_agents.model_provider import configured_model
from scripts.observability import event, logged_run

from api.schemas import FlightSearchRequest, FlightSearchResponse


class ExactSearchError(RuntimeError):
    """The flight API could not provide a valid search response."""


async def call_exact_search_api(
    criteria: FlightSearchRequest, *, api_base_url: str,
    http_client: httpx.AsyncClient | None = None,
) -> FlightSearchResponse:
    if http_client is None:
        async with httpx.AsyncClient(timeout=30) as client:
            return await call_exact_search_api(criteria, api_base_url=api_base_url, http_client=client)
    started = perf_counter()
    event("api.call", method="POST", endpoint="/flights/search", criteria=criteria.model_dump(mode="json"))
    try:
        response = await http_client.post(
            api_base_url.rstrip("/") + "/flights/search",
            json=criteria.model_dump(mode="json"), timeout=30,
        )
        event("api.response", endpoint=response.request.url.path, status=response.status_code, elapsed_ms=round((perf_counter() - started) * 1000, 2))
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        event("api.error", level=logging.ERROR, status=error.response.status_code, error_type=type(error).__name__)
        raise ExactSearchError(f"Flight search API returned HTTP {error.response.status_code}.") from error
    except httpx.RequestError as error:
        event("api.error", level=logging.ERROR, error_type=type(error).__name__)
        raise ExactSearchError("Flight search API could not be reached.") from error
    try:
        result = FlightSearchResponse.model_validate(response.json())
        event("api.results", count=len(result.offers), offer_ids=[offer.offer_id for offer in result.offers])
        event("api.results.payload", level=logging.DEBUG, result=result.model_dump(mode="json"))
        return result
    except (ValueError, ValidationError) as error:
        event("api.invalid_response", level=logging.ERROR, error_type=type(error).__name__)
        raise ExactSearchError("Flight search API returned an invalid response.") from error


def create_exact_query_agent(
    *, api_base_url: str | None = None, model=None,
    http_client: httpx.AsyncClient | None = None,
) -> Agent:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    base_url = api_base_url or os.getenv("FLIGHT_API_BASE_URL", "http://127.0.0.1:8000")

    @function_tool(failure_error_function=None)
    async def search_exact_flights(
        departure: str, departure_type: Literal["city", "airport"],
        destination: str, destination_type: Literal["city", "airport"], max_price: str,
    ) -> str:
        """Return the five cheapest flight offers from the exact-search API.

        Args:
            departure: Exact departure city name or three-letter IATA code.
            departure_type: Whether departure is a city or airport code.
            destination: Exact destination city name or three-letter IATA code.
            destination_type: Whether destination is a city or airport code.
            max_price: Inclusive EUR price ceiling as a decimal string, e.g. "300.00".
        """
        criteria = FlightSearchRequest(
            departure={"type": departure_type, "city" if departure_type == "city" else "airport_code": departure},
            destination={"type": destination_type, "city" if destination_type == "city" else "airport_code": destination},
            max_price=max_price,
        )
        response = await call_exact_search_api(criteria, api_base_url=base_url, http_client=http_client)
        return response.model_dump_json()

    return Agent(
        name="Exact flight query agent",
        handoff_description="Search flights for an explicit departure, destination, and maximum EUR price.",
        instructions=(
            "You are the exact flight search specialist. Receive validated search criteria and call "
            "search_exact_flights once, preserving the specified departure, destination, location types, "
            "and maximum EUR price. Origin means departure. Never swap the route or change the budget. "
            "Use city names as cities and IATA codes as airports according to the input's explicit type. "
            "Never invent offers or substitute a semantic destination search. Return the tool's API results."
        ),
        model=configured_model(model),
        hooks=TerminalAgentHooks(),
        tools=[search_exact_flights],
        model_settings=ModelSettings(tool_choice="required", parallel_tool_calls=False),
        tool_use_behavior="stop_on_first_tool",
    )


@logged_run("exact.run")
async def run_exact_query(
    criteria: FlightSearchRequest, *, api_base_url: str | None = None,
    model=None, http_client: httpx.AsyncClient | None = None,
    run_config: RunConfig | None = None,
) -> FlightSearchResponse:
    agent = create_exact_query_agent(api_base_url=api_base_url, model=model, http_client=http_client)
    result = await Runner.run(
        agent, input=criteria.model_dump_json(), max_turns=3, run_config=run_config,
    )
    return FlightSearchResponse.model_validate_json(result.final_output)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Run the exact flight query agent")
    parser.add_argument("--departure", required=True)
    parser.add_argument("--departure-type", choices=["city", "airport"], required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--destination-type", choices=["city", "airport"], required=True)
    parser.add_argument("--max-price", required=True)
    args = parser.parse_args()
    try:
        criteria = FlightSearchRequest(
            departure={"type": args.departure_type, "city" if args.departure_type == "city" else "airport_code": args.departure},
            destination={"type": args.destination_type, "city" if args.destination_type == "city" else "airport_code": args.destination},
            max_price=args.max_price,
        )
    except ValidationError as error:
        parser.error(str(error))
    result = asyncio.run(run_exact_query(criteria))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
