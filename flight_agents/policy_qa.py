"""Airline policy QA specialist: one function tool calling POST /policies/search."""

import argparse
import asyncio
import logging
import os
from pathlib import Path
import sys
from time import perf_counter

from agents import Agent, ModelSettings, RunConfig, Runner, function_tool
from dotenv import load_dotenv
import httpx
from pydantic import ValidationError

from api.policy_schemas import PolicySearchRequest, PolicySearchResponse
from flight_agents.logging import TerminalAgentHooks
from flight_agents.model_provider import configured_model
from scripts.observability import event, logged_run


class PolicySearchError(RuntimeError):
    """The policy search API could not provide a valid response."""


async def call_policy_search_api(
    criteria: PolicySearchRequest,
    *,
    api_base_url: str,
    http_client: httpx.AsyncClient | None = None,
) -> PolicySearchResponse:
    if http_client is None:
        async with httpx.AsyncClient(timeout=30) as client:
            return await call_policy_search_api(
                criteria, api_base_url=api_base_url, http_client=client
            )
    started = perf_counter()
    event("api.call", method="POST", endpoint="/policies/search", criteria=criteria.model_dump(mode="json"))
    try:
        response = await http_client.post(
            api_base_url.rstrip("/") + "/policies/search",
            json=criteria.model_dump(mode="json"),
            timeout=30,
        )
        event(
            "api.response",
            endpoint=response.request.url.path,
            status=response.status_code,
            elapsed_ms=round((perf_counter() - started) * 1000, 2),
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        event("api.error", level=logging.ERROR, status=error.response.status_code, error_type=type(error).__name__)
        raise PolicySearchError(f"Policy search API returned HTTP {error.response.status_code}.") from error
    except httpx.RequestError as error:
        event("api.error", level=logging.ERROR, error_type=type(error).__name__)
        raise PolicySearchError("Policy search API could not be reached.") from error
    try:
        result = PolicySearchResponse.model_validate(response.json())
        event(
            "api.results",
            count=len(result.chunks),
            citations=[f"[{chunk.airline_code}:{chunk.section_heading}]" for chunk in result.chunks],
        )
        event("api.results.payload", level=logging.DEBUG, result=result.model_dump(mode="json"))
        return result
    except (ValueError, ValidationError) as error:
        event("api.invalid_response", level=logging.ERROR, error_type=type(error).__name__)
        raise PolicySearchError("Policy search API returned an invalid response.") from error


def create_policy_qa_agent(
    *,
    api_base_url: str | None = None,
    model=None,
    http_client: httpx.AsyncClient | None = None,
) -> Agent:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    base_url = api_base_url or os.getenv("FLIGHT_API_BASE_URL", "http://127.0.0.1:8000")

    @function_tool(failure_error_function=None)
    async def search_airline_policies(
        query: str,
        airline_code: str = "",
        top_k: int = 5,
    ) -> str:
        """Search airline policy documents (baggage, fares, changes, refunds, check-in, disruptions).

        Args:
            query: Natural-language policy question.
            airline_code: Optional two- or three-character IATA airline code (e.g., "A3", "BA", "LH"), or empty string for all airlines.
            top_k: Maximum number of policy chunks to return (1-20).
        """
        normalized_code = airline_code.strip().upper() or None
        criteria = PolicySearchRequest(query=query, airline_code=normalized_code, top_k=top_k)
        response = await call_policy_search_api(criteria, api_base_url=base_url, http_client=http_client)
        return response.model_dump_json()

    return Agent(
        name="Airline policy QA agent",
        handoff_description="Answer airline policy questions (baggage, fares, refunds, changes, check-in, delays) using grounded citations.",
        instructions=(
            "You are the airline policy specialist. Always call search_airline_policies before answering. "
            "Pass airline_code (e.g., A3, BA, AF, KL, LH, TK, IB) whenever a specific airline is asked about; "
            "otherwise pass an empty string. Answer STRICTLY from the returned policy chunks—never use outside "
            "knowledge and never blend rules across different airlines. Attach inline citations formatted exactly "
            "as [AIRLINE_CODE:Section Heading] for every factual rule, fee, weight limit, or timeline you state. "
            "If the tool returns no chunks, or the returned chunks do not clearly answer the question, abstain "
            "explicitly by saying: \"I don't have enough policy information to answer that.\" and do not invent rules "
            "or citations."
        ),
        model=configured_model(model),
        hooks=TerminalAgentHooks(),
        tools=[search_airline_policies],
        model_settings=ModelSettings(tool_choice="required", parallel_tool_calls=False),
    )


@logged_run("policy.run")
async def run_policy_qa(
    query: str,
    *,
    airline_code: str | None = None,
    api_base_url: str | None = None,
    model=None,
    http_client: httpx.AsyncClient | None = None,
    run_config: RunConfig | None = None,
    hooks=None,
) -> str:
    agent = create_policy_qa_agent(api_base_url=api_base_url, model=model, http_client=http_client)
    prompt = f"[Airline: {airline_code.strip().upper()}] {query}" if airline_code else query
    result = await Runner.run(
        agent, input=prompt, max_turns=3, run_config=run_config, hooks=hooks
    )
    return result.final_output


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run the airline policy QA specialist agent")
    parser.add_argument("--query", required=True)
    parser.add_argument("--airline-code", help="Optional IATA airline code, e.g. A3")
    args = parser.parse_args()
    answer = asyncio.run(run_policy_qa(args.query, airline_code=args.airline_code))
    print(answer)


if __name__ == "__main__":
    main()
