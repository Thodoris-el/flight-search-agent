"""Live evaluation suite for the Airline Policy RAG specialist and manager agent."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from agents import SQLiteSession

from evals.eval_agent import (
    DailyQuotaExhaustedError,
    EvalRunHooks,
    _select_cases,
    is_daily_quota_error,
    is_rate_limit_error,
    percentile,
    retry_delay_seconds,
)
from flight_agents.manager import run_manager_query


DEFAULT_CASES_PATH = Path(__file__).with_name("policy_rag_cases.json")
CATEGORIES = ("direct_policy", "cross_airline", "multi_turn_combined", "abstention")
_CITATION_PATTERN = re.compile(r"\[([A-Z0-9]{2,3}):([^\[\]]+?)\]")
_ABSTENTION_PHRASES = (
    "don't have enough policy information",
    "do not have enough policy information",
    "don’t have enough policy information",
    "not enough policy information",
    "no policy information",
    "no matching policy",
    "don't have policy",
    "do not have policy",
    "cannot find any policy",
    "could not find any policy",
    "couldn't find any policy",
    "couldn’t find any policy",
    "not covered in the",
    "not specified in the",
    "unable to find",
    "no information available",
)
_NUMERIC_RULE_PATTERN = re.compile(r"(?:€\s*\d+|\b\d+\s*(?:EUR|euros?|kg|hours?|minutes?)\b)", re.IGNORECASE)


def extract_citations(text: str) -> list[tuple[str, str]]:
    return [
        (code.strip().upper(), heading.strip())
        for code, heading in _CITATION_PATTERN.findall(text or "")
    ]


def collect_retrieved_chunks(specialist_tool_calls: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for call in specialist_tool_calls:
        if call.get("name") != "search_airline_policies":
            continue
        raw_output = call.get("output")
        if not isinstance(raw_output, str):
            continue
        try:
            payload = json.loads(raw_output)
        except ValueError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("chunks"), list):
            chunks.extend(item for item in payload["chunks"] if isinstance(item, dict))
    return chunks


def collect_offer_airlines(manager_tool_calls: Sequence[dict[str, Any]]) -> set[str]:
    airlines: set[str] = set()
    for call in manager_tool_calls:
        if call.get("name") not in {"exact_flight_search", "hybrid_flight_search"}:
            continue
        raw_output = call.get("output")
        if not isinstance(raw_output, str):
            continue
        try:
            payload = json.loads(raw_output)
        except ValueError:
            continue
        for offer in (payload.get("offers") if isinstance(payload, dict) else None) or []:
            for itinerary in offer.get("itineraries") or []:
                for segment in itinerary.get("segments") or []:
                    code = segment.get("airline_code")
                    if isinstance(code, str) and code.strip():
                        airlines.add(code.strip().upper())
    return airlines


def check_policy_routing(
    expected_tools: Sequence[str],
    manager_tool_calls: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    actual = [call["name"] for call in manager_tool_calls]
    passed = all(tool in actual for tool in expected_tools) and set(actual).issubset(set(expected_tools))
    return {
        "expected_tools": list(expected_tools),
        "actual_tools": actual,
        "passed": passed,
    }


def check_airline_filter(
    expected_airline_code: str | None,
    allowed_airlines: set[str] | None,
    manager_tool_calls: Sequence[dict[str, Any]],
    specialist_tool_calls: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not expected_airline_code and not allowed_airlines:
        return {"applicable": False, "passed": True, "actual_codes": [], "errors": []}

    actual_codes: list[str] = []
    for call in specialist_tool_calls:
        if call.get("name") == "search_airline_policies":
            args = call.get("arguments")
            if isinstance(args, dict):
                code = str(args.get("airline_code") or "").strip().upper()
                actual_codes.append(code)
    if not actual_codes:
        for call in manager_tool_calls:
            if call.get("name") == "airline_policy_qa":
                args = call.get("arguments")
                if isinstance(args, dict):
                    code = str(args.get("airline_code") or "").strip().upper()
                    actual_codes.append(code)

    if not actual_codes:
        return {"applicable": True, "passed": False, "actual_codes": [], "errors": ["no policy tool call captured"]}

    if expected_airline_code:
        wanted = {expected_airline_code.strip().upper()}
    else:
        wanted = {code.upper() for code in (allowed_airlines or set())}

    passed = any(code in wanted for code in actual_codes)
    errors = [] if passed else [f"expected airline_code in {sorted(wanted)}, got {actual_codes}"]
    return {"applicable": True, "passed": passed, "actual_codes": actual_codes, "errors": errors}


def check_citations(
    final_output: str,
    retrieved_chunks: Sequence[dict[str, Any]],
    *,
    require_citations: bool,
) -> dict[str, Any]:
    cited = extract_citations(final_output)
    valid_keys = {
        (str(chunk.get("airline_code", "")).strip().upper(), str(chunk.get("section_heading", "")).strip().casefold())
        for chunk in retrieved_chunks
    }
    invalid = [
        f"[{code}:{heading}]"
        for code, heading in cited
        if (code, heading.casefold()) not in valid_keys
    ]
    if require_citations:
        passed = bool(cited) and not invalid
    else:
        passed = not invalid
    return {
        "applicable": require_citations or bool(cited),
        "present": bool(cited),
        "cited": [f"[{code}:{heading}]" for code, heading in cited],
        "invalid": invalid,
        "passed": passed,
    }


def check_abstention(final_output: str) -> dict[str, Any]:
    lowered = (final_output or "").casefold()
    has_abstention = any(phrase in lowered for phrase in _ABSTENTION_PHRASES)
    citations = extract_citations(final_output)
    fabricated_numbers = _NUMERIC_RULE_PATTERN.findall(final_output or "")
    issues = []
    if not has_abstention:
        issues.append("missing abstention wording")
    if citations:
        issues.append(f"unexpected citations on abstention: {[f'[{c}:{h}]' for c, h in citations]}")
    if fabricated_numbers:
        issues.append(f"unexpected numeric policy claims: {fabricated_numbers}")
    return {"applicable": True, "passed": not issues, "issues": issues}


def score_policy_rag_case(case: dict[str, Any], turn_traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scored_turns = []
    previous_offer_airlines: set[str] = set()
    total_latency = 0.0
    total_usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    has_error = False

    for expected_turn, trace in zip(case["turns"], turn_traces):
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
                "routing": {"passed": False},
                "airline_filter": {"applicable": bool(expected_turn.get("expected_airline_code")), "passed": False},
                "citations": {"applicable": bool(expected_turn.get("require_citations")), "passed": False},
                "abstention": {"applicable": bool(expected_turn.get("expect_abstention")), "passed": False},
            })
            continue

        manager_calls = trace.get("manager_tool_calls") or []
        specialist_calls = trace.get("specialist_tool_calls") or []
        final_output = trace.get("final_output") or ""
        retrieved_chunks = collect_retrieved_chunks(specialist_calls)

        routing = check_policy_routing(expected_turn.get("expected_tools", []), manager_calls)
        allowed_from_prev = previous_offer_airlines if expected_turn.get("airline_from_previous_offers") else None
        if expected_turn.get("airline_from_previous_offers") and not previous_offer_airlines:
            airline_filter = {
                "applicable": True,
                "passed": False,
                "actual_codes": [],
                "errors": ["previous flight search returned no airline offers"],
            }
        else:
            airline_filter = check_airline_filter(
                expected_turn.get("expected_airline_code"),
                allowed_from_prev,
                manager_calls,
                specialist_calls,
            )

        if expected_turn.get("expect_abstention"):
            citations = {"applicable": False, "passed": True, "present": False, "cited": [], "invalid": []}
            abstention = check_abstention(final_output)
        else:
            citations = check_citations(
                final_output,
                retrieved_chunks,
                require_citations=bool(expected_turn.get("require_citations", False)),
            )
            abstention = {"applicable": False, "passed": True, "issues": []}

        previous_offer_airlines.update(collect_offer_airlines(manager_calls))
        scored_turns.append({
            "message": expected_turn["message"],
            "final_output": final_output,
            "latency_seconds": latency,
            "usage": usage,
            "routing": routing,
            "airline_filter": airline_filter,
            "citations": citations,
            "abstention": abstention,
        })

    if len(scored_turns) != len(case["turns"]):
        has_error = True

    routing_passed = not has_error and all(t["routing"]["passed"] for t in scored_turns)
    filter_turns = [t["airline_filter"] for t in scored_turns if t["airline_filter"]["applicable"]]
    citation_turns = [t["citations"] for t in scored_turns if t["citations"]["applicable"]]
    abstention_turns = [t["abstention"] for t in scored_turns if t["abstention"]["applicable"]]

    return {
        "id": case["id"],
        "category": case["category"],
        "status": "error" if has_error else "ok",
        "latency_seconds": round(total_latency, 3),
        "usage": total_usage,
        "routing_passed": routing_passed,
        "filter_applicable": bool(filter_turns),
        "filter_passed": not has_error and (all(t["passed"] for t in filter_turns) if filter_turns else True),
        "citations_applicable": bool(citation_turns),
        "citations_passed": not has_error and (all(t["passed"] for t in citation_turns) if citation_turns else True),
        "abstention_applicable": bool(abstention_turns),
        "abstention_passed": not has_error and (all(t["passed"] for t in abstention_turns) if abstention_turns else True),
        "turns": scored_turns,
    }


def _rate(passed: int, total: int) -> float | None:
    return None if total == 0 else round(passed / total, 4)


def _summarize_group(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    completed = [c for c in cases if c["status"] == "ok"]
    f_cases = [c for c in cases if c["filter_applicable"]]
    c_cases = [c for c in cases if c["citations_applicable"]]
    a_cases = [c for c in cases if c["abstention_applicable"]]
    latencies = [c["latency_seconds"] for c in completed]
    return {
        "count": len(cases),
        "errors": len(cases) - len(completed),
        "routing_accuracy": _rate(sum(1 for c in cases if c["routing_passed"]), len(cases)),
        "filter_accuracy": _rate(sum(1 for c in f_cases if c["filter_passed"]), len(f_cases)),
        "citation_validity": _rate(sum(1 for c in c_cases if c["citations_passed"]), len(c_cases)),
        "abstention_accuracy": _rate(sum(1 for c in a_cases if c["abstention_passed"]), len(a_cases)),
        "latency_median_s": round(percentile(latencies, 50), 2) if latencies else None,
        "latency_p95_s": round(percentile(latencies, 95), 2) if latencies else None,
        "total_tokens": sum(c["usage"]["total_tokens"] for c in cases),
        "total_requests": sum(c["usage"]["requests"] for c in cases),
    }


def aggregate_policy_rag_metrics(scored_cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    categories: dict[str, Any] = {}
    ordered = list(CATEGORIES)
    for case in scored_cases:
        if case["category"] not in ordered:
            ordered.append(case["category"])
    for name in ordered:
        group = [c for c in scored_cases if c["category"] == name]
        if group:
            categories[name] = _summarize_group(group)
    return {"categories": categories, "overall": _summarize_group(scored_cases)}


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _fmt_sec(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def format_policy_rag_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Category | Cases | Routing | Airline Filter | Citations | Abstention | Median Latency | p95 Latency | Tokens | Requests | Errors |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = list(summary["categories"].items()) + [("overall", summary["overall"])]
    for name, data in rows:
        label = "**overall**" if name == "overall" else name
        lines.append(
            f"| {label} | {data['count']} "
            f"| {_fmt_pct(data['routing_accuracy'])} "
            f"| {_fmt_pct(data['filter_accuracy'])} "
            f"| {_fmt_pct(data['citation_validity'])} "
            f"| {_fmt_pct(data['abstention_accuracy'])} "
            f"| {_fmt_sec(data['latency_median_s'])} "
            f"| {_fmt_sec(data['latency_p95_s'])} "
            f"| {data['total_tokens']} "
            f"| {data['total_requests']} "
            f"| {data['errors']} |"
        )
    return "\n".join(lines)


async def _run_turn_with_retry(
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


async def run_policy_rag_eval(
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

    for case in cases:
        session = SQLiteSession(f"eval-policy-{case['id']}") if len(case["turns"]) > 1 else None
        turn_traces: list[dict[str, Any]] = []
        try:
            for turn in case["turns"]:
                if not first_call and delay_seconds > 0:
                    await sleep_fn(delay_seconds)
                first_call = False
                trace = await _run_turn_with_retry(
                    turn["message"],
                    session=session,
                    api_base_url=api_base_url,
                    max_retries=max_retries,
                    model=model,
                    specialist_model=specialist_model,
                    http_client=http_client,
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
            scored_cases.append(score_policy_rag_case(case, turn_traces))
        if quota_exhausted:
            break

    return {
        "quota_exhausted": quota_exhausted,
        "summary": aggregate_policy_rag_metrics(scored_cases),
        "raw_cases": raw_cases,
        "scored_cases": scored_cases,
    }


def recompute_policy_rag_results(payload: dict[str, Any]) -> dict[str, Any]:
    raw_cases = payload["raw_cases"]
    scored_cases = [score_policy_rag_case(item["case"], item["turn_traces"]) for item in raw_cases]
    return {
        "quota_exhausted": bool(payload.get("quota_exhausted", False)),
        "summary": aggregate_policy_rag_metrics(scored_cases),
        "raw_cases": raw_cases,
        "scored_cases": scored_cases,
    }


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate the live Airline Policy RAG agent")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--delay-seconds", type=float, default=6.5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--api-base-url")
    parser.add_argument("--output")
    parser.add_argument("--from-results")
    args = parser.parse_args(argv)

    if args.from_results:
        payload = json.loads(Path(args.from_results).read_text(encoding="utf-8"))
        result = recompute_policy_rag_results(payload)
    else:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        selected = _select_cases(cases, case_ids=args.case_id, limit=args.limit)
        result = asyncio.run(
            run_policy_rag_eval(
                selected,
                delay_seconds=args.delay_seconds,
                api_base_url=args.api_base_url,
            )
        )

    print(format_policy_rag_markdown(result["summary"]))
    if result["quota_exhausted"]:
        print("\nWarning: stopped early because daily LLM quota was exhausted.", file=sys.stderr)

    output_target = args.output
    if not output_target and result["quota_exhausted"]:
        output_target = str(Path(__file__).with_name("policy_rag_results_partial.json"))
    if output_target:
        out_path = Path(output_target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
