"""Deterministic policy RAG retrieval evaluation (BM25 vs HNSW vs RRF vs CrossEncoder)."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Sequence

from scripts.db import get_connection
from services.embeddings import embed_destination_query, get_embedding_model
from services.policy_rag import (
    fuse_policy_candidates,
    get_min_hnsw_similarity,
    get_min_rerank_score,
    get_min_rrf_score,
    get_rerank_candidate_pool,
    get_reranker_model,
    is_rerank_enabled,
    rerank_policy_candidates,
    search_policy_bm25_with_connection,
    search_policy_hnsw_with_connection,
)


DEFAULT_CASES_PATH = Path(__file__).with_name("policy_retrieval_cases.json")
CATEGORIES = ("exact_clause", "semantic", "cross_airline")
BASE_METHODS = ("bm25", "hnsw", "hybrid_rrf")


def _chunk_key(item: dict | tuple[str, str]) -> tuple[str, str]:
    if isinstance(item, dict):
        return (item["airline_code"].upper(), item["section_heading"].strip().casefold())
    return (item[0].upper(), item[1].strip().casefold())


def compute_policy_hit_at_k(
    ranked_chunks: Sequence[dict],
    expected_chunks: Sequence[dict],
    k: int,
) -> float:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    expected = {_chunk_key(item) for item in expected_chunks}
    return 1.0 if any(_chunk_key(chunk) in expected for chunk in ranked_chunks[:k]) else 0.0


def compute_policy_reciprocal_rank(
    ranked_chunks: Sequence[dict],
    expected_chunks: Sequence[dict],
) -> float:
    expected = {_chunk_key(item) for item in expected_chunks}
    for rank, chunk in enumerate(ranked_chunks, start=1):
        if _chunk_key(chunk) in expected:
            return 1.0 / rank
    return 0.0


def score_policy_retrieval_case(
    case: dict,
    rankings: dict[str, list[dict]],
    latencies_ms: dict[str, float] | None = None,
    *,
    methods: Sequence[str] = BASE_METHODS,
) -> dict:
    expected = case["expected_chunks"]
    latencies = latencies_ms or {}
    scores = {}
    saved_rankings = {}
    for method in methods:
        ranked = list(rankings.get(method, []))
        # Persist the full scored ranking so --from-results matches live MRR.
        saved_rankings[method] = ranked
        scores[method] = {
            "hit_at_1": compute_policy_hit_at_k(ranked, expected, 1),
            "hit_at_5": compute_policy_hit_at_k(ranked, expected, 5),
            "rr": compute_policy_reciprocal_rank(ranked, expected),
            "latency_ms": round(float(latencies.get(method, 0.0)), 2),
        }
    return {
        "id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "airline_code": case.get("airline_code"),
        "expected_chunks": expected,
        "rankings": saved_rankings,
        "latencies_ms": {m: round(float(latencies.get(m, 0.0)), 2) for m in methods},
        "scores": scores,
    }


def _average_methods(cases: Sequence[dict], methods: Sequence[str]) -> dict:
    count = len(cases)
    out = {}
    for method in methods:
        if count == 0:
            out[method] = {"hit_at_1": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "mean_latency_ms": 0.0}
        else:
            out[method] = {
                "hit_at_1": round(sum(c["scores"][method]["hit_at_1"] for c in cases) / count, 4),
                "hit_at_5": round(sum(c["scores"][method]["hit_at_5"] for c in cases) / count, 4),
                "mrr": round(sum(c["scores"][method]["rr"] for c in cases) / count, 4),
                "mean_latency_ms": round(sum(c["scores"][method]["latency_ms"] for c in cases) / count, 2),
            }
    return out


def aggregate_policy_retrieval_metrics(
    scored_cases: Sequence[dict],
    *,
    methods: Sequence[str] = BASE_METHODS,
) -> dict:
    seen = list(CATEGORIES)
    for case in scored_cases:
        if case["category"] not in seen:
            seen.append(case["category"])
    by_category = {}
    for cat in seen:
        group = [c for c in scored_cases if c["category"] == cat]
        if group:
            by_category[cat] = {"count": len(group), "methods": _average_methods(group, methods)}
    return {
        "methods": list(methods),
        "categories": by_category,
        "overall": {"count": len(scored_cases), "methods": _average_methods(scored_cases, methods)},
    }


def format_policy_retrieval_markdown(summary: dict) -> str:
    methods = summary["methods"]
    header = ["Category", "Cases"]
    align = [":---", "---:"]
    for method in methods:
        label = method.upper() if method != "hybrid_rerank" else "Rerank"
        if method == "hybrid_rrf":
            label = "RRF"
        header.extend([f"{label} H@1", f"{label} H@5", f"{label} MRR", f"{label} ms"])
        align.extend(["---:"] * 4)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]

    rows = list(summary["categories"].items()) + [("overall", summary["overall"])]
    for name, data in rows:
        label = "**overall**" if name == "overall" else name
        cells = [label, str(data["count"])]
        for method in methods:
            m = data["methods"][method]
            cells.extend([
                f"{m['hit_at_1']:.2f}",
                f"{m['hit_at_5']:.2f}",
                f"{m['mrr']:.2f}",
                f"{m['mean_latency_ms']:.1f}",
            ])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _serialize_matches(matches) -> list[dict]:
    return [
        {"airline_code": m.airline_code, "section_heading": m.section_heading}
        for m in matches
    ]


def evaluate_policy_retrieval_cases(
    cases: Sequence[dict],
    *,
    with_rerank: bool = False,
    use_production_floors: bool = True,
) -> tuple[list[dict], list[str]]:
    methods = list(BASE_METHODS) + (["hybrid_rerank"] if with_rerank else [])
    rerank_pool_size = get_rerank_candidate_pool()
    pool = max(20, rerank_pool_size)
    hnsw_floor = get_min_hnsw_similarity() if use_production_floors else -1.0
    rrf_floor = get_min_rrf_score() if use_production_floors else 0.0
    rerank_floor = get_min_rerank_score() if use_production_floors else -100.0

    # Warm up models before timing so cold-start loads do not skew latency metrics.
    if cases:
        get_embedding_model()
        if with_rerank:
            get_reranker_model()

    scored = []
    with get_connection() as connection:
        for case in cases:
            query = case["query"]
            airline_code = case.get("airline_code")

            t0 = perf_counter()
            bm25_matches = search_policy_bm25_with_connection(
                connection, query, airline_code=airline_code, limit=pool,
            )
            bm25_ms = (perf_counter() - t0) * 1000

            t1 = perf_counter()
            embedding = embed_destination_query(query)
            hnsw_matches = search_policy_hnsw_with_connection(
                connection, embedding, airline_code=airline_code, limit=pool, min_similarity=hnsw_floor,
            )
            hnsw_ms = (perf_counter() - t1) * 1000

            t2 = perf_counter()
            rrf_matches = fuse_policy_candidates(bm25_matches, hnsw_matches, limit=pool)
            rrf_output = (
                [item for item in rrf_matches if item.rrf_score >= rrf_floor]
                if use_production_floors
                else rrf_matches
            )
            rrf_ms = bm25_ms + hnsw_ms + (perf_counter() - t2) * 1000

            rankings = {
                "bm25": _serialize_matches(bm25_matches),
                "hnsw": _serialize_matches(hnsw_matches),
                "hybrid_rrf": _serialize_matches(rrf_output),
            }
            latencies = {
                "bm25": bm25_ms,
                "hnsw": hnsw_ms,
                "hybrid_rrf": rrf_ms,
            }

            if with_rerank:
                t3 = perf_counter()
                rerank_input = rrf_matches[:rerank_pool_size] if use_production_floors else rrf_matches
                reranked = rerank_policy_candidates(
                    query, rerank_input, top_k=10, min_rerank_score=rerank_floor,
                )
                rerank_ms = rrf_ms + (perf_counter() - t3) * 1000
                rankings["hybrid_rerank"] = _serialize_matches(reranked)
                latencies["hybrid_rerank"] = rerank_ms

            scored.append(score_policy_retrieval_case(case, rankings, latencies, methods=methods))
    return scored, methods


def recompute_policy_retrieval_results(payload: dict) -> dict:
    methods = payload.get("methods") or payload["summary"]["methods"]
    scored = [
        score_policy_retrieval_case(
            case,
            case["rankings"],
            case.get("latencies_ms", {}),
            methods=methods,
        )
        for case in payload["cases"]
    ]
    return {
        "methods": list(methods),
        "summary": aggregate_policy_retrieval_metrics(scored, methods=methods),
        "cases": scored,
    }


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Evaluate BM25, HNSW, RRF, and optional reranking on airline policies")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--with-rerank", action="store_true", default=is_rerank_enabled())
    parser.add_argument("--no-floors", action="store_true", help="Disable production similarity/RRF/rerank score floors")
    parser.add_argument("--output", help="Optional JSON output path")
    parser.add_argument("--from-results", help="Recompute metrics offline from a saved JSON file")
    args = parser.parse_args(argv)

    if args.from_results:
        payload = json.loads(Path(args.from_results).read_text(encoding="utf-8"))
        result = recompute_policy_retrieval_results(payload)
    else:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        scored, methods = evaluate_policy_retrieval_cases(
            cases,
            with_rerank=args.with_rerank,
            use_production_floors=not args.no_floors,
        )
        result = {
            "methods": methods,
            "summary": aggregate_policy_retrieval_metrics(scored, methods=methods),
            "cases": scored,
        }

    print(format_policy_retrieval_markdown(result["summary"]))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
