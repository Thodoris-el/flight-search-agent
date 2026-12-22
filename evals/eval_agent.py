"""Live evaluation suite for the flight-search manager agent."""

import argparse
import asyncio
import json
import math
import re
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import httpx
from agents import RunHooks, SQLiteSession

from flight_agents.manager import run_manager_query
from flight_agents.model_provider import close_cached_clients
from scripts.seed_airlines import AIRLINES
from scripts.seed_airports import AIRPORTS


MANAGER_NAME = "Flight search manager"
SEARCH_TOOLS = frozenset({"exact_flight_search", "hybrid_flight_search"})
DEFAULT_CASES_PATH = Path(__file__).with_name("agent_cases.json")
KNOWN_AIRPORT_CODES = frozenset(airport["iata"].upper() for airport in AIRPORTS)
AIRLINE_PREFIX_PATTERN = "|".join(re.escape(airline["iata"].upper()) for airline in AIRLINES)

_SP = r"[\s\u00a0\u202f]*"
_NUM = r"(\d+(?:,\d{3})*(?:\.\d{1,2})?)"
_PRICE_PATTERNS = (
    re.compile(rf"€{_SP}{_NUM}", re.IGNORECASE),
    re.compile(rf"\bEUR{_SP}{_NUM}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM}{_SP}(?:EUR|euros?)\b", re.IGNORECASE),
)
_FLIGHT_NUMBER_PATTERN = re.compile(rf"\b(?:{AIRLINE_PREFIX_PATTERN})\d{{3,4}}\b")
_OFFER_ID_PATTERN = re.compile(r"\boffer[_\s-]*id\s*[:=#]?\s*(\d+)\b", re.IGNORECASE)
_IATA_TOKEN_PATTERN = re.compile(r"\b([A-Z]{3})\b")
_EMPTY_RESPONSE_PHRASES = (
    "no flight",
    "no offer",
    "no matching",
    "no match",
    "no results",
    "couldn't find",
    "couldn’t find",
    "could not find",
    "did not find",
    "didn't find",
    "didn’t find",
    "none found",
    "0 offers",
    "0 flights",
    "no available",
    "unable to find",
    "found no",
    "nothing matched",
    "not find any",
)
_DAILY_QUOTA_MARKERS = (
    "requests per day",
    "tokens per day",
    "rpd",
    "tpd",
    "daily quota",
    "daily limit",
)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when the hosted LLM provider reports an exhausted daily quota."""


class EvalRunHooks(RunHooks):
    """Capture manager and nested specialist tool calls and token usage via SDK hooks."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._in_flight: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.manager_tool_calls: list[dict[str, Any]] = []
        self.specialist_tool_calls: list[dict[str, Any]] = []
        self.llm_calls: list[dict[str, Any]] = []

    async def on_llm_end(self, context, agent, response):
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (input_tokens + output_tokens))
        requests = int(getattr(usage, "requests", 1) or 1)
        self.llm_calls.append({
            "agent": agent.name,
            "requests": requests,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        })

    async def on_tool_start(self, context, agent, tool):
        raw_args = getattr(context, "tool_arguments", None)
        parsed_args = None
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except ValueError:
                parsed_args = None
        record = {
            "agent": agent.name,
            "name": tool.name,
            "arguments_raw": raw_args,
            "arguments": parsed_args,
            "output": None,
        }
        self._in_flight[(agent.name, tool.name)].append(record)
        if agent.name == MANAGER_NAME:
            self.manager_tool_calls.append(record)
        else:
            self.specialist_tool_calls.append(record)

    async def on_tool_end(self, context, agent, tool, result):
        stack = self._in_flight[(agent.name, tool.name)]
        if stack:
            record = stack.pop()
            record["output"] = result if isinstance(result, str) else str(result)

    def usage_summary(self) -> dict[str, int]:
        return {
            "requests": sum(call["requests"] for call in self.llm_calls),
            "input_tokens": sum(call["input_tokens"] for call in self.llm_calls),
            "output_tokens": sum(call["output_tokens"] for call in self.llm_calls),
            "total_tokens": sum(call["total_tokens"] for call in self.llm_calls),
        }


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = Decimal(str(value).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite():
        return None
    return dec


def extract_currency_prices(text: str) -> list[Decimal]:
    found: list[Decimal] = []
    seen_spans: set[tuple[int, int]] = set()
    for pattern in _PRICE_PATTERNS:
        for match in pattern.finditer(text or ""):
            num_span = match.span(1)
            if num_span in seen_spans:
                continue
            seen_spans.add(num_span)
            value = _to_decimal(match.group(1))
            if value is not None:
                found.append(value)
    return found


def check_routing(
    expected_tool: str | None,
    manager_tool_calls: Sequence[dict[str, Any]],
    specialist_tool_calls: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    actual_tools = [call["name"] for call in manager_tool_calls]
    specialist_tools = [call["name"] for call in specialist_tool_calls]
    if expected_tool is None:
        passed = len(actual_tools) == 0 and len(specialist_tools) == 0
        reason = "ok" if passed else f"expected no tool call, got manager={actual_tools}, specialist={specialist_tools}"
    else:
        passed = actual_tools == [expected_tool]
        reason = "ok" if passed else f"expected [{expected_tool}], got {actual_tools}"
    return {
        "expected_tool": expected_tool,
        "actual_tools": actual_tools,
        "specialist_tools": specialist_tools,
        "passed": passed,
        "reason": reason,
    }


def check_arguments(
    expected_tool: str | None,
    expected_args: dict[str, Any] | None,
    manager_tool_calls: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if expected_tool is None or not expected_args:
        return {"applicable": False, "passed": True, "errors": []}

    matching = [call for call in manager_tool_calls if call["name"] == expected_tool]
    if not matching:
        return {
            "applicable": True,
            "passed": False,
            "errors": [f"tool '{expected_tool}' was not called"],
        }

    args = matching[0].get("arguments")
    if not isinstance(args, dict):
        return {
            "applicable": True,
            "passed": False,
            "errors": ["tool arguments could not be parsed as a JSON object"],
        }

    errors = []
    for key in ("departure_type", "destination_type"):
        if key in expected_args:
            actual = args.get(key)
            if not isinstance(actual, str) or actual.strip().lower() != expected_args[key].strip().lower():
                errors.append(f"{key}: expected {expected_args[key]!r}, got {actual!r}")

    for key in ("departure", "destination"):
        if key in expected_args:
            actual = args.get(key)
            if not isinstance(actual, str) or actual.strip().lower() != expected_args[key].strip().lower():
                errors.append(f"{key}: expected {expected_args[key]!r}, got {actual!r}")

    if "max_price" in expected_args:
        expected_price = _to_decimal(expected_args["max_price"])
        actual_price = _to_decimal(args.get("max_price"))
        if expected_price is None or actual_price is None or actual_price != expected_price:
            errors.append(f"max_price: expected {expected_args['max_price']!r}, got {args.get('max_price')!r}")

    if expected_tool == "hybrid_flight_search":
        desc = args.get("destination_description")
        if not isinstance(desc, str) or not desc.strip():
            errors.append("destination_description: expected non-empty string")
        elif expected_args.get("description_must_contain_any"):
            lowered = desc.casefold()
            keywords = [kw.casefold() for kw in expected_args["description_must_contain_any"]]
            if not any(kw in lowered for kw in keywords):
                errors.append(
                    f"destination_description: expected one of {expected_args['description_must_contain_any']}, got {desc!r}"
                )

    return {"applicable": True, "passed": not errors, "errors": errors}


def _collect_grounded_facts(
    manager_tool_calls: Sequence[dict[str, Any]],
) -> tuple[bool, int, set[Decimal], set[str], set[str], set[int], set[Decimal], set[str]]:
    has_search_tool = False
    offer_count = 0
    grounded_prices: set[Decimal] = set()
    grounded_airports: set[str] = set()
    grounded_flights: set[str] = set()
    grounded_offer_ids: set[int] = set()
    allowed_budget_prices: set[Decimal] = set()
    arg_airports: set[str] = set()

    for call in manager_tool_calls:
        if call["name"] not in SEARCH_TOOLS:
            continue
        has_search_tool = True
        args = call.get("arguments")
        if isinstance(args, dict):
            budget = _to_decimal(args.get("max_price"))
            if budget is not None:
                allowed_budget_prices.add(budget)
            for key in ("departure", "destination"):
                value = args.get(key)
                if isinstance(value, str):
                    for code in _IATA_TOKEN_PATTERN.findall(value.upper()):
                        arg_airports.add(code)

        raw_output = call.get("output")
        if not isinstance(raw_output, str):
            continue
        try:
            payload = json.loads(raw_output)
        except ValueError:
            continue
        offers = payload.get("offers") if isinstance(payload, dict) else None
        if not isinstance(offers, list):
            continue
        offer_count += len(offers)
        for offer in offers:
            if not isinstance(offer, dict):
                continue
            price = _to_decimal(offer.get("price"))
            if price is not None:
                grounded_prices.add(price)
            offer_id = offer.get("offer_id")
            if isinstance(offer_id, int) and not isinstance(offer_id, bool):
                grounded_offer_ids.add(offer_id)
            for itinerary in offer.get("itineraries") or []:
                for segment in itinerary.get("segments") or []:
                    if isinstance(segment.get("flight_number"), str):
                        grounded_flights.add(segment["flight_number"].upper())
                    for endpoint in ("origin", "destination"):
                        airport = segment.get(endpoint)
                        if isinstance(airport, dict) and isinstance(airport.get("airport_code"), str):
                            grounded_airports.add(airport["airport_code"].upper())

    return (
        has_search_tool,
        offer_count,
        grounded_prices,
        grounded_airports,
        grounded_flights,
        grounded_offer_ids,
        allowed_budget_prices,
        arg_airports,
    )


def check_faithfulness(
    final_output: str,
    manager_tool_calls: Sequence[dict[str, Any]],
    *,
    prompt_texts: Sequence[str] = (),
    expect_empty: bool = False,
) -> dict[str, Any]:
    (
        has_search_tool,
        offer_count,
        grounded_prices,
        grounded_airports,
        grounded_flights,
        grounded_offer_ids,
        allowed_budget_prices,
        arg_airports,
    ) = _collect_grounded_facts(manager_tool_calls)

    if not has_search_tool:
        return {
            "applicable": False,
            "passed": True,
            "issues": [],
            "reported_prices": [],
            "grounded_offer_count": 0,
        }

    prompt_prices: set[Decimal] = set()
    prompt_airports: set[str] = set()
    for text in prompt_texts:
        prompt_prices.update(extract_currency_prices(text))
        for code in _IATA_TOKEN_PATTERN.findall((text or "").upper()):
            prompt_airports.add(code)

    allowed_prices = grounded_prices | allowed_budget_prices | prompt_prices
    allowed_airports = grounded_airports | arg_airports | prompt_airports
    issues: list[str] = []

    reported_prices = extract_currency_prices(final_output)
    ungrounded_prices = [str(price) for price in reported_prices if price not in allowed_prices]
    if ungrounded_prices:
        issues.append(f"ungrounded prices: {ungrounded_prices}")

    reported_flights = sorted(set(_FLIGHT_NUMBER_PATTERN.findall((final_output or "").upper())))
    ungrounded_flights = [fn for fn in reported_flights if fn not in grounded_flights]
    if ungrounded_flights:
        issues.append(f"ungrounded flight numbers: {ungrounded_flights}")

    reported_offer_ids = [int(match) for match in _OFFER_ID_PATTERN.findall(final_output or "")]
    ungrounded_offer_ids = sorted({oid for oid in reported_offer_ids if oid not in grounded_offer_ids})
    if ungrounded_offer_ids:
        issues.append(f"ungrounded offer IDs: {ungrounded_offer_ids}")

    reported_airports = sorted(
        {code for code in _IATA_TOKEN_PATTERN.findall(final_output or "") if code in KNOWN_AIRPORT_CODES}
    )
    ungrounded_airports = [code for code in reported_airports if code not in allowed_airports]
    if ungrounded_airports:
        issues.append(f"ungrounded airport codes: {ungrounded_airports}")

    if offer_count == 0 or expect_empty:
        lowered = (final_output or "").casefold()
        if offer_count == 0 and not any(phrase in lowered for phrase in _EMPTY_RESPONSE_PHRASES):
            issues.append("tool returned 0 offers but final response lacks honest no-matches messaging")
        if expect_empty and offer_count > 0:
            issues.append(f"expected empty tool result, got {offer_count} offers")

    return {
        "applicable": True,
        "passed": not issues,
        "issues": issues,
        "reported_prices": [str(price) for price in reported_prices],
        "grounded_offer_count": offer_count,
    }


def score_agent_case(case: dict[str, Any], turn_traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    prompt_history: list[str] = []
    scored_turns = []
    total_latency = 0.0
    total_usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    has_error = False

    for expected_turn, trace in zip(case["turns"], turn_traces):
        prompt_history.append(expected_turn["message"])
        latency = float(trace.get("latency_seconds", 0.0))
        total_latency += latency
        usage = trace.get("usage") or {}
        for key in total_usage:
            total_usage[key] += int(usage.get(key, 0) or 0)

        if trace.get("error"):
            has_error = True
            scored_turns.append({
                "message": expected_turn["message"],
                "error": trace["error"],
                "latency_seconds": latency,
                "usage": usage,
                "routing": {"expected_tool": expected_turn.get("expected_tool"), "actual_tools": [], "passed": False, "reason": trace["error"]},
                "arguments": {"applicable": expected_turn.get("expected_tool") is not None, "passed": False, "errors": [trace["error"]]},
                "faithfulness": {"applicable": False, "passed": False, "issues": [trace["error"]]},
            })
            continue

        manager_calls = trace.get("manager_tool_calls") or []
        specialist_calls = trace.get("specialist_tool_calls") or []
        final_output = trace.get("final_output") or ""
        routing = check_routing(expected_turn.get("expected_tool"), manager_calls, specialist_calls)
        arguments = check_arguments(expected_turn.get("expected_tool"), expected_turn.get("expected_args"), manager_calls)
        faithfulness = check_faithfulness(
            final_output,
            manager_calls,
            prompt_texts=list(prompt_history),
            expect_empty=bool(expected_turn.get("expect_empty", False)),
        )
        scored_turns.append({
            "message": expected_turn["message"],
            "final_output": final_output,
            "latency_seconds": latency,
            "usage": usage,
            "manager_tool_calls": manager_calls,
            "specialist_tool_calls": specialist_calls,
            "routing": routing,
            "arguments": arguments,
            "faithfulness": faithfulness,
        })

    if len(scored_turns) != len(case["turns"]):
        has_error = True

    routing_passed = not has_error and all(t["routing"]["passed"] for t in scored_turns)
    arg_turns = [t["arguments"] for t in scored_turns if t["arguments"]["applicable"]]
    args_applicable = bool(arg_turns)
    args_passed = not has_error and (all(t["passed"] for t in arg_turns) if args_applicable else True)
    faith_turns = [t["faithfulness"] for t in scored_turns if t["faithfulness"]["applicable"]]
    faith_applicable = bool(faith_turns)
    faith_passed = not has_error and (all(t["passed"] for t in faith_turns) if faith_applicable else True)

    return {
        "id": case["id"],
        "category": case["category"],
        "status": "error" if has_error else "ok",
        "latency_seconds": round(total_latency, 3),
        "usage": total_usage,
        "routing_passed": routing_passed,
        "args_applicable": args_applicable,
        "args_passed": args_passed,
        "faith_applicable": faith_applicable,
        "faith_passed": faith_passed,
        "turns": scored_turns,
    }


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] + fraction * (ordered[high] - ordered[low])


def _rate(passed: int, total: int) -> float | None:
    if total == 0:
        return None
    return round(passed / total, 4)


def _summarize_group(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    completed = [c for c in cases if c["status"] == "ok"]
    arg_cases = [c for c in cases if c["args_applicable"]]
    faith_cases = [c for c in cases if c["faith_applicable"]]
    latencies = [c["latency_seconds"] for c in completed]
    return {
        "count": len(cases),
        "errors": len(cases) - len(completed),
        "routing_accuracy": _rate(sum(1 for c in cases if c["routing_passed"]), len(cases)),
        "arg_accuracy": _rate(sum(1 for c in arg_cases if c["args_passed"]), len(arg_cases)),
        "faithfulness_rate": _rate(sum(1 for c in faith_cases if c["faith_passed"]), len(faith_cases)),
        "latency_median_s": round(percentile(latencies, 50), 2) if latencies else None,
        "latency_p95_s": round(percentile(latencies, 95), 2) if latencies else None,
        "total_tokens": sum(c["usage"]["total_tokens"] for c in cases),
        "total_requests": sum(c["usage"]["requests"] for c in cases),
    }


def aggregate_agent_metrics(scored_cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    categories: dict[str, Any] = {}
    ordered_names = ["exact", "hybrid", "clarify", "edge_empty", "multi_turn"]
    for case in scored_cases:
        if case["category"] not in ordered_names:
            ordered_names.append(case["category"])
    for name in ordered_names:
        group = [case for case in scored_cases if case["category"] == name]
        if group:
            categories[name] = _summarize_group(group)
    return {
        "categories": categories,
        "overall": _summarize_group(scored_cases),
    }


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _fmt_sec(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def format_agent_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Category | Cases | Routing Acc | Arg Acc | Faithfulness | Median Latency | p95 Latency | Total Tokens | LLM Requests | Errors |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [(name, data) for name, data in summary["categories"].items()]
    rows.append(("overall", summary["overall"]))
    for name, data in rows:
        label = "**overall**" if name == "overall" else name
        lines.append(
            f"| {label} | {data['count']} "
            f"| {_fmt_pct(data['routing_accuracy'])} "
            f"| {_fmt_pct(data['arg_accuracy'])} "
            f"| {_fmt_pct(data['faithfulness_rate'])} "
            f"| {_fmt_sec(data['latency_median_s'])} "
            f"| {_fmt_sec(data['latency_p95_s'])} "
            f"| {data['total_tokens']} "
            f"| {data['total_requests']} "
            f"| {data['errors']} |"
        )
    return "\n".join(lines)


def _get_header(error: BaseException, header_name: str) -> str | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    for key, value in headers.items():
        if key.lower() == header_name.lower():
            return str(value)
    return None


def is_rate_limit_error(error: BaseException) -> bool:
    if getattr(error, "status_code", None) == 429:
        return True
    return type(error).__name__ == "RateLimitError"


def is_daily_quota_error(error: BaseException) -> bool:
    if not is_rate_limit_error(error):
        return False
    message = str(error).casefold()
    if any(marker in message for marker in _DAILY_QUOTA_MARKERS):
        return True
    retry_after = _get_header(error, "retry-after")
    if retry_after is not None:
        try:
            if float(retry_after) > 300:
                return True
        except ValueError:
            pass
    return False


def retry_delay_seconds(
    error: BaseException,
    attempt: int,
    *,
    base_delay: float = 5.0,
    max_delay: float = 60.0,
) -> float:
    retry_after = _get_header(error, "retry-after")
    if retry_after is not None:
        try:
            return min(max_delay, max(0.0, float(retry_after)))
        except ValueError:
            pass
    return min(max_delay, base_delay * (2 ** attempt))


async def run_turn_with_retry(
    message: str,
    *,
    session,
    api_base_url: str | None,
    max_retries: int = 3,
    model=None,
    specialist_model=None,
    http_client=None,
    run_config=None,
    sleep_fn=asyncio.sleep,
) -> dict[str, Any]:
    prior_items = await session.get_items() if session is not None else None
    for attempt in range(max_retries + 1):
        hooks = EvalRunHooks()
        started = perf_counter()
        try:
            result = await run_manager_query(
                message,
                session=session,
                api_base_url=api_base_url,
                model=model,
                specialist_model=specialist_model,
                http_client=http_client,
                run_config=run_config,
                hooks=hooks,
            )
            return {
                "final_output": result.final_output,
                "latency_seconds": round(perf_counter() - started, 3),
                "usage": hooks.usage_summary(),
                "manager_tool_calls": hooks.manager_tool_calls,
                "specialist_tool_calls": hooks.specialist_tool_calls,
                "error": None,
            }
        except Exception as error:
            if is_rate_limit_error(error):
                if is_daily_quota_error(error):
                    raise DailyQuotaExhaustedError(str(error)) from error
                if attempt < max_retries:
                    if session is not None:
                        await session.clear_session()
                        if prior_items:
                            await session.add_items(prior_items)
                    delay = retry_delay_seconds(error, attempt)
                    print(
                        f"Rate limit (429), retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})...",
                        file=sys.stderr,
                    )
                    await sleep_fn(delay)
                    continue
            return {
                "final_output": "",
                "latency_seconds": round(perf_counter() - started, 3),
                "usage": hooks.usage_summary(),
                "manager_tool_calls": hooks.manager_tool_calls,
                "specialist_tool_calls": hooks.specialist_tool_calls,
                "error": f"{type(error).__name__}: {error}",
            }


_run_turn_with_retry = run_turn_with_retry


async def run_agent_eval(
    cases: Sequence[dict[str, Any]],
    *,
    delay_seconds: float = 6.5,
    api_base_url: str | None = None,
    max_retries: int = 3,
    model=None,
    specialist_model=None,
    http_client=None,
    run_config=None,
    sleep_fn=asyncio.sleep,
) -> dict[str, Any]:
    raw_cases: list[dict[str, Any]] = []
    scored_cases: list[dict[str, Any]] = []
    quota_exhausted = False
    first_call = True
    owns_client = http_client is None
    client = httpx.AsyncClient(timeout=30) if owns_client else http_client

    try:
        for case in cases:
            session = SQLiteSession(f"eval-{case['id']}") if len(case["turns"]) > 1 else None
            turn_traces: list[dict[str, Any]] = []
            try:
                for turn in case["turns"]:
                    if not first_call and delay_seconds > 0:
                        await sleep_fn(delay_seconds)
                    first_call = False
                    trace = await run_turn_with_retry(
                        turn["message"],
                        session=session,
                        api_base_url=api_base_url,
                        max_retries=max_retries,
                        model=model,
                        specialist_model=specialist_model,
                        http_client=client,
                        run_config=run_config,
                        sleep_fn=sleep_fn,
                    )
                    turn_traces.append(trace)
                    if trace["error"]:
                        break
            except DailyQuotaExhaustedError as error:
                print(f"Daily quota exhausted during {case['id']}: {error}", file=sys.stderr)
                quota_exhausted = True
            finally:
                if session is not None:
                    session.close()

            if turn_traces:
                raw_cases.append({"case": case, "turn_traces": turn_traces})
                scored_cases.append(score_agent_case(case, turn_traces))
            if quota_exhausted:
                break
    finally:
        if owns_client:
            await client.aclose()
        if model is None and specialist_model is None:
            await close_cached_clients()

    return {
        "quota_exhausted": quota_exhausted,
        "summary": aggregate_agent_metrics(scored_cases),
        "raw_cases": raw_cases,
        "scored_cases": scored_cases,
    }


def recompute_agent_results(payload: dict[str, Any]) -> dict[str, Any]:
    raw_cases = payload["raw_cases"]
    scored_cases = [score_agent_case(item["case"], item["turn_traces"]) for item in raw_cases]
    return {
        "quota_exhausted": bool(payload.get("quota_exhausted", False)),
        "summary": aggregate_agent_metrics(scored_cases),
        "raw_cases": raw_cases,
        "scored_cases": scored_cases,
    }


def _select_cases(
    cases: Sequence[dict[str, Any]],
    *,
    case_ids: Sequence[str] | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    selected = list(cases)
    if case_ids:
        wanted = set(case_ids)
        selected = [case for case in selected if case["id"] in wanted]
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be non-negative")
        selected = selected[:limit]
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate the live flight-search manager agent")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="Path to agent_cases.json")
    parser.add_argument("--delay-seconds", type=float, default=6.5, help="Delay between sequential LLM runs")
    parser.add_argument("--limit", type=int, help="Run at most N cases")
    parser.add_argument("--case-id", action="append", help="Run only the specified case ID (repeatable)")
    parser.add_argument("--api-base-url", help="Override FLIGHT_API_BASE_URL for the live flight API")
    parser.add_argument("--output", help="Path to save raw traces and computed metrics JSON")
    parser.add_argument("--from-results", help="Recompute metrics offline from a saved results JSON")
    args = parser.parse_args(argv)

    if args.from_results:
        payload = json.loads(Path(args.from_results).read_text(encoding="utf-8"))
        result = recompute_agent_results(payload)
    else:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        selected = _select_cases(cases, case_ids=args.case_id, limit=args.limit)
        result = asyncio.run(
            run_agent_eval(
                selected,
                delay_seconds=args.delay_seconds,
                api_base_url=args.api_base_url,
            )
        )

    print(format_agent_markdown(result["summary"]))
    if result["quota_exhausted"]:
        print("\nWarning: stopped early because daily LLM quota was exhausted.", file=sys.stderr)

    output_target = args.output
    if not output_target and result["quota_exhausted"]:
        output_target = str(Path(__file__).with_name("agent_results_partial.json"))
    if output_target:
        output_path = Path(output_target)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved results to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
