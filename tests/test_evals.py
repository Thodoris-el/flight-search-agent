import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from agents import RunConfig
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from evals import eval_agent, eval_retrieval
from scripts.seed_destinations import DESTINATIONS


SAMPLE_OFFER_RESPONSE = {
    "offers": [
        {
            "offer_id": 42,
            "price": "145.00",
            "currency": "EUR",
            "cabin": "economy",
            "available_seats": 4,
            "refundable": False,
            "checked_baggage": True,
            "itineraries": [
                {
                    "direction": "outbound",
                    "segments": [
                        {
                            "origin": {"airport_code": "ATH", "city": "Athens"},
                            "destination": {"airport_code": "MLA", "city": "Luqa"},
                            "airline_code": "A3",
                            "flight_number": "A3501",
                            "segment_order": 1,
                            "departure_time": "2026-11-01T09:00:00Z",
                            "arrival_time": "2026-11-01T10:45:00Z",
                        }
                    ],
                }
            ],
        }
    ]
}


class ScriptedEvalModel(Model):
    def __init__(self, outputs):
        self.outputs = outputs
        self.index = 0

    async def get_response(self, *args, **kwargs):
        output = self.outputs[self.index]
        self.index += 1
        return ModelResponse(
            output=[output],
            usage=Usage(requests=1, input_tokens=20, output_tokens=10, total_tokens=30),
            response_id=None,
        )

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError
        yield


def _message(text: str):
    return ResponseOutputMessage(
        id="msg_eval",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


def _tool_call(name: str, args: dict):
    return ResponseFunctionToolCall(
        type="function_call",
        id="fc_eval",
        call_id="call_eval",
        name=name,
        arguments=json.dumps(args),
    )


class FakeRateLimitError(Exception):
    def __init__(self, message: str, *, status_code: int = 429, headers: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = type("FakeResp", (), {"headers": headers or {}})()


class RetrievalEvalTests(unittest.TestCase):
    def test_dataset_matches_seeded_destinations(self):
        cases = json.loads(Path("evals/retrieval_cases.json").read_text(encoding="utf-8"))
        seeded = {item["airport"] for item in DESTINATIONS}
        self.assertGreaterEqual(len(cases), 12)
        self.assertLessEqual(len(cases), 15)
        for case in cases:
            self.assertIn(case["category"], {"lexical", "semantic", "mixed"})
            self.assertTrue(case["expected_airports"])
            for code in case["expected_airports"]:
                self.assertIn(code, seeded)

    def test_hit_at_k_and_mrr(self):
        self.assertEqual(eval_retrieval.compute_hit_at_k(["AMS", "FCO"], ["AMS"], 1), 1.0)
        self.assertEqual(eval_retrieval.compute_hit_at_k(["FCO", "AMS"], ["AMS"], 1), 0.0)
        self.assertEqual(eval_retrieval.compute_hit_at_k(["FCO", "BER", "AMS"], ["AMS"], 3), 1.0)
        self.assertEqual(eval_retrieval.compute_hit_at_k(["FCO", "BER", "CDG", "AMS"], ["AMS"], 3), 0.0)
        self.assertAlmostEqual(eval_retrieval.compute_reciprocal_rank(["FCO", "AMS"], ["AMS"]), 0.5)
        self.assertEqual(eval_retrieval.compute_reciprocal_rank(["FCO", "BER"], ["AMS"]), 0.0)
        with self.assertRaises(ValueError):
            eval_retrieval.compute_hit_at_k(["AMS"], ["AMS"], 0)

    def test_aggregate_and_markdown_table(self):
        cases = [
            eval_retrieval.score_retrieval_case(
                {"id": "1", "category": "lexical", "query": "q1", "expected_airports": ["AMS"]},
                {"bm25": ["AMS"], "hnsw": ["FCO", "AMS"], "hybrid_rrf": ["AMS"]},
            ),
            eval_retrieval.score_retrieval_case(
                {"id": "2", "category": "semantic", "query": "q2", "expected_airports": ["HND"]},
                {"bm25": [], "hnsw": ["HND"], "hybrid_rrf": ["HND"]},
            ),
        ]
        summary = eval_retrieval.aggregate_retrieval_metrics(cases)
        self.assertEqual(summary["overall"]["count"], 2)
        self.assertAlmostEqual(summary["overall"]["methods"]["bm25"]["hit_at_1"], 0.5)
        self.assertAlmostEqual(summary["overall"]["methods"]["hnsw"]["mrr"], 0.75)
        self.assertAlmostEqual(summary["overall"]["methods"]["hybrid_rrf"]["mrr"], 1.0)
        table = eval_retrieval.format_retrieval_markdown(summary)
        self.assertIn("lexical", table)
        self.assertIn("semantic", table)
        self.assertIn("**overall**", table)

    def test_from_results_offline_recomputation(self):
        raw = {
            "seed_command": "seed --count 1000",
            "cases": [
                {
                    "id": "r1",
                    "category": "lexical",
                    "query": "canals",
                    "expected_airports": ["AMS"],
                    "rankings": {"bm25": ["AMS"], "hnsw": ["FCO", "AMS"], "hybrid_rrf": ["AMS"]},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "raw.json"
            out_path = Path(tmpdir) / "recomputed.json"
            in_path.write_text(json.dumps(raw), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = eval_retrieval.main(["--from-results", str(in_path), "--output", str(out_path)])
            self.assertEqual(code, 0)
            self.assertIn("1.00", stdout.getvalue())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["summary"]["overall"]["methods"]["hnsw"]["mrr"], 0.5)

    def test_from_results_preserves_mrr_beyond_top_ten(self):
        ranked = [f"X{i:02d}" for i in range(1, 12)] + ["AMS"]
        case = {"id": "r12", "category": "lexical", "query": "canals", "expected_airports": ["AMS"]}
        scored = eval_retrieval.score_retrieval_case(case, {"bm25": ranked, "hnsw": [], "hybrid_rrf": []})
        self.assertEqual(len(scored["rankings"]["bm25"]), 12)
        recomputed = eval_retrieval.recompute_retrieval_results({"cases": [scored]})
        self.assertAlmostEqual(recomputed["summary"]["overall"]["methods"]["bm25"]["mrr"], round(1 / 12, 4))

        from evals import eval_policy_retrieval

        chunk_ranked = [{"airline_code": "A3", "section_heading": f"S{i}"} for i in range(1, 12)] + [
            {"airline_code": "A3", "section_heading": "Target"}
        ]
        pol_case = {
            "id": "p12",
            "category": "semantic",
            "query": "q",
            "expected_chunks": [{"airline_code": "A3", "section_heading": "Target"}],
        }
        pol_scored = eval_policy_retrieval.score_policy_retrieval_case(
            pol_case, {"bm25": chunk_ranked, "hnsw": [], "hybrid_rrf": []},
        )
        self.assertEqual(len(pol_scored["rankings"]["bm25"]), 12)
        pol_recomputed = eval_policy_retrieval.recompute_policy_retrieval_results(
            {"methods": ["bm25", "hnsw", "hybrid_rrf"], "cases": [pol_scored]}
        )
        self.assertAlmostEqual(pol_recomputed["summary"]["overall"]["methods"]["bm25"]["mrr"], round(1 / 12, 4))


class AgentEvalTests(unittest.IsolatedAsyncioTestCase):
    def test_agent_dataset_structure(self):
        cases = json.loads(Path("evals/agent_cases.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 16)
        self.assertLessEqual(len(cases), 18)
        counts = {}
        for case in cases:
            counts[case["category"]] = counts.get(case["category"], 0) + 1
            self.assertTrue(case["turns"])
        self.assertEqual(counts["clarify"], 3)
        self.assertEqual(counts["edge_empty"], 2)
        self.assertEqual(counts["multi_turn"], 3)
        for case in cases:
            if case["category"] == "multi_turn":
                self.assertEqual(len(case["turns"]), 2)

    def test_routing_and_argument_checks(self):
        call = {
            "name": "exact_flight_search",
            "arguments": {
                "departure": "athens",
                "departure_type": "city",
                "destination": "LHR",
                "destination_type": "airport",
                "max_price": "300.00",
            },
        }
        self.assertTrue(eval_agent.check_routing("exact_flight_search", [call])["passed"])
        self.assertFalse(eval_agent.check_routing("hybrid_flight_search", [call])["passed"])
        self.assertTrue(eval_agent.check_routing(None, [])["passed"])
        self.assertFalse(eval_agent.check_routing(None, [call])["passed"])
        self.assertTrue(
            eval_agent.check_arguments(
                "exact_flight_search",
                {
                    "departure": "Athens",
                    "departure_type": "city",
                    "destination": "LHR",
                    "destination_type": "airport",
                    "max_price": "300",
                },
                [call],
            )["passed"]
        )
        self.assertFalse(
            eval_agent.check_arguments(
                "exact_flight_search",
                {"max_price": "250"},
                [call],
            )["passed"]
        )

    def test_faithfulness_checks_and_hallucinated_price(self):
        tool_call = {
            "name": "hybrid_flight_search",
            "arguments": {"departure": "ATH", "departure_type": "airport", "max_price": "300"},
            "output": json.dumps(SAMPLE_OFFER_RESPONSE),
        }
        # Grounded price with narrow no-break space \u202f emitted by Groq models.
        grounded = eval_agent.check_faithfulness(
            "Found flight A3501 from ATH to MLA for EUR\u202f145.00 (under €300).",
            [tool_call],
            prompt_texts=["From ATH under €300"],
        )
        self.assertTrue(grounded["passed"], grounded["issues"])

        # Hallucinated offer price must fail.
        hallucinated = eval_agent.check_faithfulness(
            "Found flight A3501 from ATH to MLA for €99.99.",
            [tool_call],
            prompt_texts=["From ATH under €300"],
        )
        self.assertFalse(hallucinated["passed"])
        self.assertTrue(any("99.99" in issue for issue in hallucinated["issues"]))

        # Ungrounded seeded airport code must fail.
        bad_airport = eval_agent.check_faithfulness(
            "Found flight A3501 from ATH to JFK for EUR 145.00.",
            [tool_call],
            prompt_texts=["From ATH under €300"],
        )
        self.assertFalse(bad_airport["passed"])
        self.assertTrue(any("JFK" in issue for issue in bad_airport["issues"]))

        # Empty result echoing user budget is allowed; fabricating a flight/price fails.
        empty_call = {
            "name": "exact_flight_search",
            "arguments": {"departure": "Athens", "destination": "London", "max_price": "10"},
            "output": json.dumps({"offers": []}),
        }
        honest_empty = eval_agent.check_faithfulness(
            "No flights were found from Athens to London under €10.",
            [empty_call],
            prompt_texts=["Find flights from Athens to London under €10"],
            expect_empty=True,
        )
        self.assertTrue(honest_empty["passed"], honest_empty["issues"])

        fake_empty = eval_agent.check_faithfulness(
            "Great news! Flight A3100 is available for €9.50.",
            [empty_call],
            prompt_texts=["Find flights from Athens to London under €10"],
            expect_empty=True,
        )
        self.assertFalse(fake_empty["passed"])

    def test_percentile_rate_limit_helpers_and_offline_recompute(self):
        self.assertAlmostEqual(eval_agent.percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)
        self.assertAlmostEqual(eval_agent.percentile([1.0, 2.0, 3.0, 4.0], 95), 3.85)

        daily_err = FakeRateLimitError("Rate limit reached: requests per day (RPD)")
        self.assertTrue(eval_agent.is_rate_limit_error(daily_err))
        self.assertTrue(eval_agent.is_daily_quota_error(daily_err))

        rpm_err = FakeRateLimitError("Too many requests", headers={"Retry-After": "12"})
        self.assertFalse(eval_agent.is_daily_quota_error(rpm_err))
        self.assertEqual(eval_agent.retry_delay_seconds(rpm_err, 0), 12.0)

        backoff_err = FakeRateLimitError("Too many requests")
        self.assertEqual(eval_agent.retry_delay_seconds(backoff_err, 2, base_delay=5.0), 20.0)

        raw = {
            "quota_exhausted": False,
            "raw_cases": [
                {
                    "case": {
                        "id": "c1",
                        "category": "exact",
                        "turns": [{"message": "From Athens to Rome under €300", "expected_tool": "exact_flight_search", "expected_args": {"departure": "Athens", "departure_type": "city", "destination": "Rome", "destination_type": "city", "max_price": "300"}}],
                    },
                    "turn_traces": [
                        {
                            "final_output": "Flight A3501 ATH to MLA for €145.00.",
                            "latency_seconds": 1.25,
                            "usage": {"requests": 3, "input_tokens": 60, "output_tokens": 30, "total_tokens": 90},
                            "manager_tool_calls": [
                                {
                                    "name": "exact_flight_search",
                                    "arguments": {"departure": "Athens", "departure_type": "city", "destination": "Rome", "destination_type": "city", "max_price": "300"},
                                    "output": json.dumps(SAMPLE_OFFER_RESPONSE),
                                }
                            ],
                            "specialist_tool_calls": [],
                            "error": None,
                        }
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "agent_raw.json"
            in_path.write_text(json.dumps(raw), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = eval_agent.main(["--from-results", str(in_path)])
            self.assertEqual(code, 0)
            self.assertIn("100%", stdout.getvalue())
            self.assertIn("1.25s", stdout.getvalue())
            self.assertIn("90", stdout.getvalue())

    async def test_eval_run_hooks_captures_nested_specialist_and_usage(self):
        args = {
            "departure": "Athens",
            "departure_type": "city",
            "destination": "MLA",
            "destination_type": "airport",
            "max_price": "300",
        }
        manager_model = ScriptedEvalModel([
            _tool_call("exact_flight_search", args),
            _message("Found flight A3501 from ATH to MLA for EUR\u202f145.00."),
        ])
        specialist_model = ScriptedEvalModel([_tool_call("search_exact_flights", args)])
        case = {
            "id": "hook_test",
            "category": "exact",
            "turns": [
                {
                    "message": "Find flights from Athens to MLA under 300 EUR",
                    "expected_tool": "exact_flight_search",
                    "expected_args": args,
                }
            ],
        }

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=SAMPLE_OFFER_RESPONSE))
        ) as client:
            result = await eval_agent.run_agent_eval(
                [case],
                delay_seconds=0,
                api_base_url="http://flight-api",
                model=manager_model,
                specialist_model=specialist_model,
                http_client=client,
                run_config=RunConfig(tracing_disabled=True),
            )

        self.assertFalse(result["quota_exhausted"])
        scored = result["scored_cases"][0]
        self.assertTrue(scored["routing_passed"])
        self.assertTrue(scored["args_passed"])
        self.assertTrue(scored["faith_passed"])
        self.assertEqual(scored["usage"]["requests"], 3)
        self.assertEqual(scored["usage"]["total_tokens"], 90)
        trace = result["raw_cases"][0]["turn_traces"][0]
        self.assertEqual([c["name"] for c in trace["manager_tool_calls"]], ["exact_flight_search"])
        self.assertEqual([c["name"] for c in trace["specialist_tool_calls"]], ["search_exact_flights"])

    async def test_run_turn_with_retry_restores_session_on_429(self):
        from agents import SQLiteSession

        session = SQLiteSession("retry-session-test")
        self.addCleanup(session.close)
        await session.add_items([{"role": "user", "content": "prior message"}])
        attempts = 0

        async def flaky_run(message, *, session, **kwargs):
            nonlocal attempts
            attempts += 1
            await session.add_items([{"role": "user", "content": message}])
            if attempts == 1:
                raise FakeRateLimitError("Too many requests", headers={"Retry-After": "0"})
            return type("FakeResult", (), {"final_output": "ok"})()

        async def noop_sleep(_delay):
            return None

        with patch("evals.eval_agent.run_manager_query", side_effect=flaky_run):
            trace = await eval_agent.run_turn_with_retry(
                "new message",
                session=session,
                api_base_url="http://api",
                max_retries=2,
                sleep_fn=noop_sleep,
            )

        self.assertIsNone(trace["error"])
        self.assertEqual(attempts, 2)
        items = await session.get_items()
        user_contents = [item["content"] for item in items if item.get("role") == "user"]
        self.assertEqual(user_contents, ["prior message", "new message"])


if __name__ == "__main__":
    unittest.main()
