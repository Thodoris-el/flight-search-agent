"""Deterministic offline/DB evaluation for BM25, HNSW, and Hybrid RRF retrieval."""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from api.schemas import HybridFlightSearchRequest
from psycopg.rows import dict_row
from scripts.db import get_connection
from services.airports import resolve_airport_codes
from services.bm25 import search_bm25_with_connection
from services.embeddings import embed_destination_query
from services.flight_eligibility import FLIGHT_ELIGIBILITY_SQL
from services.hnsw import search_hnsw_with_connection
from services.rrf import reciprocal_rank_fusion


REPRODUCIBLE_SEED_COMMAND = (
    ".\\.venv\\Scripts\\python.exe -m scripts.seed "
    "--count 1000 --seed 42 --start-date 2026-10-04 --round-trip-ratio 0.5"
)
METHODS = ("bm25", "hnsw", "hybrid_rrf")
CATEGORIES = ("lexical", "semantic", "mixed")
DEFAULT_CASES_PATH = Path(__file__).with_name("retrieval_cases.json")


def compute_reciprocal_rank(
    ranked_airports: Sequence[str],
    expected_airports: Sequence[str],
) -> float:
    expected = {code.upper() for code in expected_airports}
    for rank, code in enumerate(ranked_airports, start=1):
        if code.upper() in expected:
            return 1.0 / rank
    return 0.0


def compute_hit_at_k(
    ranked_airports: Sequence[str],
    expected_airports: Sequence[str],
    k: int,
) -> float:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    expected = {code.upper() for code in expected_airports}
    return 1.0 if any(code.upper() in expected for code in ranked_airports[:k]) else 0.0


def score_retrieval_case(case: dict, rankings: dict[str, list[str]]) -> dict:
    expected = case["expected_airports"]
    scores = {}
    top_airports = {}
    for method in METHODS:
        ranked = list(rankings.get(method, []))
        top_airports[method] = ranked[:10]
        scores[method] = {
            "hit_at_1": compute_hit_at_k(ranked, expected, 1),
            "hit_at_3": compute_hit_at_k(ranked, expected, 3),
            "rr": compute_reciprocal_rank(ranked, expected),
        }
    return {
        "id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "expected_airports": list(expected),
        "rankings": top_airports,
        "scores": scores,
    }


def _average_method_scores(scored_cases: Sequence[dict]) -> dict[str, dict[str, float]]:
    count = len(scored_cases)
    metrics = {}
    for method in METHODS:
        if count == 0:
            metrics[method] = {"hit_at_1": 0.0, "hit_at_3": 0.0, "mrr": 0.0}
        else:
            metrics[method] = {
                "hit_at_1": round(sum(c["scores"][method]["hit_at_1"] for c in scored_cases) / count, 4),
                "hit_at_3": round(sum(c["scores"][method]["hit_at_3"] for c in scored_cases) / count, 4),
                "mrr": round(sum(c["scores"][method]["rr"] for c in scored_cases) / count, 4),
            }
    return metrics


def aggregate_retrieval_metrics(scored_cases: Sequence[dict]) -> dict:
    seen_categories = list(CATEGORIES)
    for case in scored_cases:
        if case["category"] not in seen_categories:
            seen_categories.append(case["category"])

    by_category = {}
    for category in seen_categories:
        group = [case for case in scored_cases if case["category"] == category]
        if group:
            by_category[category] = {
                "count": len(group),
                "methods": _average_method_scores(group),
            }

    return {
        "categories": by_category,
        "overall": {
            "count": len(scored_cases),
            "methods": _average_method_scores(scored_cases),
        },
    }


def format_retrieval_markdown(summary: dict) -> str:
    lines = [
        "| Category | Cases | BM25 Hit@1 | BM25 Hit@3 | BM25 MRR | HNSW Hit@1 | HNSW Hit@3 | HNSW MRR | Hybrid Hit@1 | Hybrid Hit@3 | Hybrid MRR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [(name, data) for name, data in summary["categories"].items()]
    rows.append(("overall", summary["overall"]))
    for name, data in rows:
        label = "**overall**" if name == "overall" else name
        bm25 = data["methods"]["bm25"]
        hnsw = data["methods"]["hnsw"]
        hybrid = data["methods"]["hybrid_rrf"]
        lines.append(
            f"| {label} | {data['count']} "
            f"| {bm25['hit_at_1']:.2f} | {bm25['hit_at_3']:.2f} | {bm25['mrr']:.2f} "
            f"| {hnsw['hit_at_1']:.2f} | {hnsw['hit_at_3']:.2f} | {hnsw['mrr']:.2f} "
            f"| {hybrid['hit_at_1']:.2f} | {hybrid['hit_at_3']:.2f} | {hybrid['mrr']:.2f} |"
        )
    return "\n".join(lines)


def evaluate_retrieval_cases(cases: Sequence[dict]) -> list[dict]:
    scored = []
    with get_connection() as connection:
        for case in cases:
            criteria = HybridFlightSearchRequest(
                departure=case["departure"],
                max_price=case["max_price"],
                destination_description=case["query"],
            )
            with connection.cursor(row_factory=dict_row) as cursor:
                departure_codes = resolve_airport_codes(cursor, criteria.departure)
                if departure_codes:
                    cursor.execute(
                        "SELECT d.id FROM destinations d WHERE " + FLIGHT_ELIGIBILITY_SQL,
                        (departure_codes, criteria.max_price),
                    )
                    eligible_ids = {row["id"] for row in cursor.fetchall()}
                else:
                    eligible_ids = set()

            if not departure_codes or not eligible_ids:
                bm25_matches = []
                hnsw_matches = []
                rrf_matches = []
            else:
                bm25_matches = search_bm25_with_connection(
                    connection,
                    criteria.destination_description,
                    limit=20,
                    eligible_destination_ids=eligible_ids,
                )
                embedding = embed_destination_query(criteria.destination_description)
                hnsw_matches = search_hnsw_with_connection(
                    connection,
                    embedding,
                    departure_codes=departure_codes,
                    max_price=criteria.max_price,
                    limit=20,
                )
                rrf_matches = reciprocal_rank_fusion(bm25_matches, hnsw_matches, limit=10)

            rankings = {
                "bm25": [match.airport_code for match in bm25_matches],
                "hnsw": [match.airport_code for match in hnsw_matches],
                "hybrid_rrf": [match.airport_code for match in rrf_matches],
            }
            scored.append(score_retrieval_case(case, rankings))
    return scored


def recompute_retrieval_results(payload: dict) -> dict:
    scored = [score_retrieval_case(case, case["rankings"]) for case in payload["cases"]]
    return {
        "seed_command": payload.get("seed_command", REPRODUCIBLE_SEED_COMMAND),
        "summary": aggregate_retrieval_metrics(scored),
        "cases": scored,
    }


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Evaluate BM25, HNSW, and Hybrid RRF destination retrieval",
    )
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="Path to retrieval_cases.json")
    parser.add_argument("--output", help="Optional path to save per-case rankings and summary JSON")
    parser.add_argument("--from-results", help="Recompute metrics offline from a saved results JSON")
    args = parser.parse_args(argv)

    if args.from_results:
        raw_payload = json.loads(Path(args.from_results).read_text(encoding="utf-8"))
        result = recompute_retrieval_results(raw_payload)
    else:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        scored = evaluate_retrieval_cases(cases)
        result = {
            "seed_command": REPRODUCIBLE_SEED_COMMAND,
            "summary": aggregate_retrieval_metrics(scored),
            "cases": scored,
        }

    print(f"Seed command: `{result['seed_command']}`\n")
    print(format_retrieval_markdown(result["summary"]))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved results to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
