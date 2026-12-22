import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from agents import RunConfig, SQLiteSession
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from fastapi.testclient import TestClient
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from psycopg import OperationalError

from api.main import app
from api.policy_schemas import PolicySearchRequest
from evals import eval_policy_rag, eval_policy_retrieval
from flight_agents.manager import run_manager_query
from flight_agents.policy_qa import PolicySearchError, call_policy_search_api
from scripts import ingest_policies
from scripts.seed_airlines import AIRLINES
from services import policy_rag


SAMPLE_POLICY_RESPONSE = {
    "chunks": [
        {
            "chunk_id": 10,
            "airline_code": "A3",
            "section_heading": "Cabin Baggage",
            "source_path": "docs/policies/a3_aegean.md",
            "content": "Economy passengers may bring one cabin bag up to 8 kg (56x45x25 cm).",
            "rrf_score": 0.032,
            "rerank_score": 4.2,
            "bm25_rank": 1,
            "hnsw_rank": 1,
        }
    ]
}

SAMPLE_FLIGHT_RESPONSE = {
    "offers": [
        {
            "offer_id": 7,
            "price": "120.00",
            "currency": "EUR",
            "cabin": "economy",
            "available_seats": 4,
            "refundable": False,
            "checked_baggage": False,
            "itineraries": [
                {
                    "direction": "outbound",
                    "segments": [
                        {
                            "origin": {"airport_code": "ATH", "city": "Athens"},
                            "destination": {"airport_code": "LHR", "city": "London"},
                            "airline_code": "A3",
                            "flight_number": "A3600",
                            "segment_order": 1,
                            "departure_time": "2026-11-01T09:00:00Z",
                            "arrival_time": "2026-11-01T11:30:00Z",
                        }
                    ],
                }
            ],
        }
    ]
}


class ScriptedModel(Model):
    def __init__(self, outputs):
        self.outputs = outputs
        self.index = 0

    async def get_response(self, *args, **kwargs):
        output = self.outputs[self.index]
        self.index += 1
        return ModelResponse(
            output=[output],
            usage=Usage(requests=1, input_tokens=15, output_tokens=10, total_tokens=25),
            response_id=None,
        )

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError
        yield


def _message(text: str):
    return ResponseOutputMessage(
        id="msg_pol",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


def _tool_call(name: str, args: dict):
    return ResponseFunctionToolCall(
        type="function_call",
        id="fc_pol",
        call_id="call_pol",
        name=name,
        arguments=json.dumps(args),
    )


def _unit_vector(index: int = 0) -> list[float]:
    vec = [0.0] * 384
    vec[index] = 1.0
    return vec


class PolicyChunkingAndIngestionTests(unittest.TestCase):
    def test_all_seeded_airlines_have_policy_docs(self):
        docs = ingest_policies.load_policy_documents(ingest_policies.DEFAULT_POLICIES_DIR)
        doc_codes = {doc.airline_code for doc in docs}
        seeded_codes = {airline["iata"] for airline in AIRLINES}
        self.assertEqual(doc_codes, seeded_codes)
        for doc in docs:
            self.assertGreaterEqual(len(doc.chunks), 6)

    def test_heading_splitting_and_overlap_window(self):
        md = (
            "# Demo Airline Policy Guide\n"
            "Airline Code: A3\n"
            "Effective Date: 2026-10-01\n\n"
            "## Baggage\n"
            "Short section content.\n\n"
            "### Special Items\n"
            + " ".join(f"word{i}" for i in range(25))
        )
        doc = ingest_policies.chunk_policy_document(md, "docs/policies/demo.md", max_words=10, overlap_words=3)
        self.assertEqual(doc.airline_code, "A3")
        self.assertEqual(doc.chunks[0].section_heading, "Baggage")
        self.assertEqual(doc.chunks[0].content, "Short section content.")
        sub_chunks = [c for c in doc.chunks if c.section_heading == "Baggage > Special Items"]
        self.assertGreater(len(sub_chunks), 2)
        first_words = sub_chunks[0].content.split()
        second_words = sub_chunks[1].content.split()
        self.assertEqual(first_words[-3:], second_words[:3])

    def test_sha256_skip_and_reingest_on_change(self):
        md = "# Demo\nAirline Code: A3\n\n## Rules\nInitial rule text.\n"
        doc = ingest_policies.chunk_policy_document(md, "docs/policies/demo.md")

        connection = MagicMock()
        connection.transaction.return_value.__enter__.return_value = None
        cursor = connection.cursor.return_value.__enter__.return_value
        embed_fn = MagicMock(return_value=[_unit_vector(0)])

        # Unchanged hash with matching chunk count and zero NULL embeddings -> skip.
        cursor.fetchone.side_effect = [(1, doc.content_hash), (len(doc.chunks), 0)]
        skipped_stats = ingest_policies.ingest_policy_files(connection, [doc], embed_fn=embed_fn)
        self.assertEqual(skipped_stats, {"ingested": 0, "skipped": 1, "chunks_written": 0, "deleted": 0})
        embed_fn.assert_not_called()

        # Changed hash -> re-embed and rewrite chunks.
        cursor.fetchone.side_effect = [(1, "stale-hash"), (len(doc.chunks), 0), (1,)]
        updated_stats = ingest_policies.ingest_policy_files(connection, [doc], embed_fn=embed_fn)
        self.assertEqual(updated_stats, {"ingested": 1, "skipped": 0, "chunks_written": 1, "deleted": 0})
        embed_fn.assert_called_once()

    def test_prune_deletes_removed_policy_documents(self):
        md = "# Demo\nAirline Code: A3\n\n## Rules\nInitial rule text.\n"
        doc = ingest_policies.chunk_policy_document(md, "docs/policies/demo.md")

        connection = MagicMock()
        connection.transaction.return_value.__enter__.return_value = None
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchone.side_effect = [(1, doc.content_hash), (len(doc.chunks), 0)]
        cursor.rowcount = 2

        stats = ingest_policies.ingest_policy_files(
            connection, [doc], embed_fn=MagicMock(), prune=True,
        )
        self.assertEqual(stats, {"ingested": 0, "skipped": 1, "chunks_written": 0, "deleted": 2})
        delete_calls = [
            call for call in cursor.execute.call_args_list
            if "DELETE FROM policy_documents" in call.args[0]
        ]
        self.assertEqual(len(delete_calls), 1)
        self.assertEqual(delete_calls[0].args[1], (["docs/policies/demo.md"],))


class PolicyRetrievalTests(unittest.TestCase):
    def test_bm25_filtering_preserves_full_corpus_stats(self):
        docs = [
            policy_rag.PolicyChunkDocument(1, "A3", "Baggage", "a3.md", "baggage baggage baggage cabin"),
            policy_rag.PolicyChunkDocument(2, "BA", "Baggage", "ba.md", "baggage refund flexible"),
            policy_rag.PolicyChunkDocument(3, "LH", "Refunds", "lh.md", "rail voucher delay"),
        ]
        full = policy_rag.rank_policy_chunks_bm25("baggage", docs)
        filtered = policy_rag.rank_policy_chunks_bm25("baggage", docs, airline_code="ba")
        self.assertEqual([m.chunk_id for m in filtered], [2])
        self.assertEqual(filtered[0].score, next(m.score for m in full if m.chunk_id == 2))

    def test_rrf_reranker_ordering_and_thresholds(self):
        bm25_matches = [
            policy_rag.PolicyBM25Match(1, "A3", "Cabin Baggage", "a3.md", "8 kg cabin bag", 2.0),
            policy_rag.PolicyBM25Match(2, "A3", "Checked Baggage", "a3.md", "23 kg checked bag", 1.5),
        ]
        hnsw_matches = [
            policy_rag.PolicyHNSWMatch(1, "A3", "Cabin Baggage", "a3.md", "8 kg cabin bag", 0.1),
            policy_rag.PolicyHNSWMatch(2, "A3", "Checked Baggage", "a3.md", "23 kg checked bag", 0.2),
        ]
        fused = policy_rag.fuse_policy_candidates(bm25_matches, hnsw_matches, limit=5)
        self.assertEqual([m.chunk_id for m in fused], [1, 2])
        self.assertIsNone(fused[0].rerank_score)

        # Mock reranker flips ranking to put chunk 2 first.
        reranked = policy_rag.rerank_policy_candidates(
            "checked bag",
            fused,
            top_k=5,
            reranker=lambda q, passages: [0.5, 4.0],
            min_rerank_score=0.0,
        )
        self.assertEqual([m.chunk_id for m in reranked], [2, 1])
        self.assertEqual(reranked[0].rerank_score, 4.0)

        # Below-threshold abstention returns empty list.
        abstained = policy_rag.rerank_policy_candidates(
            "unrelated",
            fused,
            top_k=5,
            reranker=lambda q, passages: [-5.0, -3.5],
            min_rerank_score=-2.0,
        )
        self.assertEqual(abstained, [])

    def test_rrf_floor_abstention(self):
        connection = MagicMock()
        low_match = [policy_rag.PolicyBM25Match(1, "A3", "Cabin", "a3.md", "8 kg", 0.5)]
        with patch("services.policy_rag.search_policy_bm25_with_connection", return_value=low_match), \
                patch("services.policy_rag.search_policy_hnsw_with_connection", return_value=[]):
            results = policy_rag.search_policy_chunks_with_connection(
                connection,
                "cabin",
                rerank_enabled=False,
                embed_fn=lambda q: _unit_vector(0),
                min_rrf_score=0.02,
            )
        self.assertEqual(results, [])

    def test_default_rrf_floor_filters_single_source_tail_and_keeps_top(self):
        self.assertEqual(policy_rag.get_min_rrf_score(), 0.016)
        connection = MagicMock()
        bm25_only = [
            policy_rag.PolicyBM25Match(i, "A3", f"S{i}", "a3.md", f"text {i}", 10.0 - i)
            for i in range(1, 6)
        ]
        with patch("services.policy_rag.search_policy_bm25_with_connection", return_value=bm25_only), \
                patch("services.policy_rag.search_policy_hnsw_with_connection", return_value=[]):
            results = policy_rag.search_policy_chunks_with_connection(
                connection, "text", rerank_enabled=False, embed_fn=lambda q: _unit_vector(0),
            )
        # Single-source ranks 1 (1/61=0.01639) and 2 (1/62=0.01613) pass; ranks 3-5 (<=1/63=0.01587) are filtered.
        self.assertEqual([r.chunk_id for r in results], [1, 2])

    def test_invalid_env_vars_fall_back_to_defaults(self):
        with patch.dict(os.environ, {
            "POLICY_MIN_RRF_SCORE": "abc",
            "POLICY_RERANK_CANDIDATES": "bad",
            "POLICY_MIN_RERANK_SCORE": "NaN",
            "POLICY_MIN_HNSW_SIMILARITY": "inf",
        }), self.assertLogs("flight_search", level="WARNING"):
            self.assertEqual(policy_rag.get_min_rrf_score(), 0.016)
            self.assertEqual(policy_rag.get_rerank_candidate_pool(), 15)
            self.assertEqual(policy_rag.get_min_rerank_score(), -2.0)
            self.assertEqual(policy_rag.get_min_hnsw_similarity(), 0.25)


class PolicyAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        patcher = patch("api.policy_routes.find_policy_chunks", return_value=[
            policy_rag.PolicyChunkMatch(
                chunk_id=10,
                airline_code="A3",
                section_heading="Cabin Baggage",
                source_path="docs/policies/a3_aegean.md",
                content="8 kg cabin bag.",
                rrf_score=0.032,
                rerank_score=None,
                bm25_rank=1,
                hnsw_rank=1,
            )
        ])
        self.find = patcher.start()
        self.addCleanup(patcher.stop)

    def test_normalizes_airline_code_and_returns_chunks(self):
        resp = self.client.post("/policies/search", json={"query": " cabin bag ", "airline_code": " a3 ", "top_k": 3})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["chunks"][0]["airline_code"], "A3")
        self.find.assert_called_once_with("cabin bag", airline_code="A3", top_k=3)

    def test_validation_rejects_bad_inputs(self):
        for payload in (
            {"query": "   "},
            {"query": "baggage", "airline_code": "   "},
            {"query": "baggage", "airline_code": "LONG"},
            {"query": "baggage", "top_k": 0},
            {"query": "baggage", "top_k": True},
            {"query": "baggage", "extra": 1},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/policies/search", json=payload).status_code, 422)

    def test_openapi_operation_id_and_503(self):
        schema = self.client.get("/openapi.json").json()
        self.assertEqual(schema["paths"]["/policies/search"]["post"]["operationId"], "search_airline_policies")
        self.find.side_effect = OperationalError("db down")
        resp = self.client.post("/policies/search", json={"query": "baggage"})
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json(), {"detail": "Flight database is unavailable."})


class PolicyAgentAndEvalTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_api_errors_propagate(self):
        criteria = PolicySearchRequest(query="cabin baggage", airline_code="A3")
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"detail": "down"}))
        ) as client:
            with self.assertRaisesRegex(PolicySearchError, "503"):
                await call_policy_search_api(criteria, api_base_url="http://api", http_client=client)

        def timeout_handler(req):
            raise httpx.ReadTimeout("timeout", request=req)

        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
            with self.assertRaisesRegex(PolicySearchError, "could not be reached"):
                await call_policy_search_api(criteria, api_base_url="http://api", http_client=client)

    async def test_manager_routes_policy_and_combined_multiturn(self):
        def handler(request):
            if request.url.path == "/flights/search":
                return httpx.Response(200, json=SAMPLE_FLIGHT_RESPONSE)
            if request.url.path == "/policies/search":
                return httpx.Response(200, json=SAMPLE_POLICY_RESPONSE)
            return httpx.Response(404)

        mgr_model = ScriptedModel([
            _tool_call("exact_flight_search", {
                "departure": "Athens", "departure_type": "city",
                "destination": "LHR", "destination_type": "airport", "max_price": "300",
            }),
            _message("Cheapest option is A3600 for EUR 120.00."),
            _tool_call("airline_policy_qa", {"query": "Economy cabin baggage limit", "airline_code": "A3"}),
            _message("Aegean allows one 8 kg cabin bag [A3:Cabin Baggage]."),
        ])
        spec_model = ScriptedModel([
            _tool_call("search_exact_flights", {
                "departure": "Athens", "departure_type": "city",
                "destination": "LHR", "destination_type": "airport", "max_price": "300",
            }),
            _tool_call("search_airline_policies", {"query": "Economy cabin baggage limit", "airline_code": "A3"}),
            _message("Aegean allows one 8 kg cabin bag [A3:Cabin Baggage]."),
        ])
        case = {
            "id": "combined_1",
            "category": "multi_turn_combined",
            "turns": [
                {"message": "Find Athens to LHR under 300 EUR", "expected_tools": ["exact_flight_search"]},
                {
                    "message": "What is that airline's cabin baggage policy?",
                    "expected_tools": ["airline_policy_qa"],
                    "airline_from_previous_offers": True,
                    "require_citations": True,
                },
            ],
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await eval_policy_rag.run_policy_rag_eval(
                [case],
                delay_seconds=0,
                api_base_url="http://api",
                model=mgr_model,
                specialist_model=spec_model,
                http_client=client,
                run_config=RunConfig(tracing_disabled=True),
            )
        scored = result["scored_cases"][0]
        self.assertTrue(scored["routing_passed"])
        self.assertTrue(scored["filter_passed"])
        self.assertTrue(scored["citations_passed"])

    def test_policy_agent_enforces_required_tool_choice(self):
        from flight_agents.policy_qa import create_policy_qa_agent

        agent = create_policy_qa_agent(model="configured-model")
        self.assertEqual(agent.model_settings.tool_choice, "required")
        self.assertTrue(agent.reset_tool_choice)

    def test_strict_policy_routing_filter_and_error_denominator(self):
        self.assertFalse(
            eval_policy_rag.check_policy_routing(
                ["airline_policy_qa"],
                [{"name": "airline_policy_qa"}, {"name": "airline_policy_qa"}],
            )["passed"]
        )
        self.assertFalse(
            eval_policy_rag.check_airline_filter(
                "A3",
                None,
                [],
                [
                    {"name": "search_airline_policies", "arguments": {"airline_code": "BA"}},
                    {"name": "search_airline_policies", "arguments": {"airline_code": "A3"}},
                ],
            )["passed"]
        )
        errored_case = {
            "id": "err_multi",
            "category": "multi_turn_combined",
            "turns": [
                {
                    "message": "What about that airline's baggage?",
                    "expected_tools": ["airline_policy_qa"],
                    "airline_from_previous_offers": True,
                    "require_citations": True,
                }
            ],
        }
        scored = eval_policy_rag.score_policy_rag_case(errored_case, [{"error": "boom"}])
        self.assertTrue(scored["filter_applicable"])
        self.assertFalse(scored["filter_passed"])

    def test_policy_eval_datasets_and_scoring(self):
        ret_cases = json.loads(Path("evals/policy_retrieval_cases.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(ret_cases), 12)
        self.assertLessEqual(len(ret_cases), 16)

        rag_cases = json.loads(Path("evals/policy_rag_cases.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(rag_cases), 12)
        self.assertLessEqual(len(rag_cases), 16)
        self.assertEqual(sum(1 for c in rag_cases if c["category"] == "abstention"), 4)

        retrieved = [{"airline_code": "A3", "section_heading": "Cabin Baggage"}]
        self.assertTrue(eval_policy_rag.check_citations("Max 8 kg [A3:Cabin Baggage].", retrieved, require_citations=True)["passed"])
        self.assertFalse(eval_policy_rag.check_citations("Max 8 kg [BA:Cabin Baggage].", retrieved, require_citations=True)["passed"])
        self.assertFalse(eval_policy_rag.check_citations("Max 8 kg with no citation.", retrieved, require_citations=True)["passed"])

        self.assertTrue(eval_policy_rag.check_abstention("I don't have enough policy information to answer that.")["passed"])
        self.assertFalse(eval_policy_rag.check_abstention("Delta charges €35 [DL:Checked Baggage].")["passed"])

        raw_ret = {
            "methods": ["bm25", "hnsw", "hybrid_rrf"],
            "cases": [{
                "id": "p1", "category": "semantic", "query": "q", "airline_code": "A3",
                "expected_chunks": retrieved,
                "rankings": {"bm25": [], "hnsw": retrieved, "hybrid_rrf": retrieved},
                "latencies_ms": {"bm25": 2.0, "hnsw": 10.0, "hybrid_rrf": 12.5},
            }],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "ret.json"
            p.write_text(json.dumps(raw_ret), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(eval_policy_retrieval.main(["--from-results", str(p)]), 0)
            self.assertIn("1.00", stdout.getvalue())

        raw_rag = {
            "quota_exhausted": False,
            "raw_cases": [{
                "case": {
                    "id": "r1", "category": "direct_policy",
                    "turns": [{"message": "A3 cabin bag?", "expected_tools": ["airline_policy_qa"], "expected_airline_code": "A3", "require_citations": True}],
                },
                "turn_traces": [{
                    "final_output": "Max 8 kg [A3:Cabin Baggage].",
                    "latency_seconds": 1.1,
                    "usage": {"requests": 3, "input_tokens": 30, "output_tokens": 20, "total_tokens": 50},
                    "manager_tool_calls": [{"name": "airline_policy_qa", "arguments": {"query": "A3 cabin bag", "airline_code": "A3"}, "output": "ok"}],
                    "specialist_tool_calls": [{"name": "search_airline_policies", "arguments": {"query": "A3 cabin bag", "airline_code": "A3"}, "output": json.dumps(SAMPLE_POLICY_RESPONSE)}],
                    "error": None,
                }],
            }],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "rag.json"
            p.write_text(json.dumps(raw_rag), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(eval_policy_rag.main(["--from-results", str(p)]), 0)
            self.assertIn("100%", stdout.getvalue())


@unittest.skipUnless(os.getenv("FLIGHT_TEST_DATABASE_URL"), "Set FLIGHT_TEST_DATABASE_URL for PostgreSQL checks")
class PolicyRAGDatabaseTests(unittest.TestCase):
    def setUp(self):
        import test_seed_database

        test_seed_database.SeedDatabaseTests.setUp(self)

    def test_schema_ingest_skip_and_hybrid_search(self):
        md_a3 = "# Aegean\nAirline Code: A3\n\n## Cabin Baggage\nAegean allows 8 kg cabin bag.\n"
        md_ba = "# British Airways\nAirline Code: BA\n\n## Cabin Baggage\nBritish Airways allows 23 kg cabin bag.\n"
        docs = [
            ingest_policies.chunk_policy_document(md_a3, "docs/policies/a3.md"),
            ingest_policies.chunk_policy_document(md_ba, "docs/policies/ba.md"),
        ]
        vecs = {"A3": _unit_vector(0), "BA": _unit_vector(1)}
        embed = lambda texts: [vecs["A3"] if "(A3)" in t else vecs["BA"] for t in texts]

        first = ingest_policies.ingest_policy_files(self.connection, docs, embed_fn=embed)
        self.assertEqual(first, {"ingested": 2, "skipped": 0, "chunks_written": 2, "deleted": 0})

        second = ingest_policies.ingest_policy_files(self.connection, docs, embed_fn=embed)
        self.assertEqual(second, {"ingested": 0, "skipped": 2, "chunks_written": 0, "deleted": 0})

        results = policy_rag.search_policy_chunks_with_connection(
            self.connection,
            "cabin bag",
            airline_code="A3",
            top_k=5,
            rerank_enabled=False,
            embed_fn=lambda q: _unit_vector(0),
            min_rrf_score=0.0,
            min_hnsw_similarity=0.0,
        )
        self.assertEqual([r.airline_code for r in results], ["A3"])
        self.assertEqual(results[0].section_heading, "Cabin Baggage")


if __name__ == "__main__":
    unittest.main()
