# Flight Search & Airline Policy RAG Agent

This project combines PostgreSQL + pgvector, FastAPI, SentenceTransformers, and the OpenAI Agents SDK into a conversational flight-search and airline-policy assistant. A manager agent orchestrates three single-tool specialists over HTTP for exact flight search, hybrid semantic destination search (BM25 + HNSW + RRF), and citation-grounded airline policy RAG (with optional CrossEncoder reranking). Deterministic retrieval benchmarks and live agent evaluations live under `evals/`, backed by a reproducible 1,000-offer dataset and 7 synthetic airline policy guides.

```mermaid
flowchart LR
    user["User / CLI"] --> manager["Manager Agent (flight_agents.manager)"]
    manager --> exact_agent["Exact Specialist (exact_query)"]
    manager --> hybrid_agent["Hybrid Specialist (hybrid_query)"]
    manager --> policy_agent["Policy QA Specialist (policy_qa)"]

    exact_agent --> exact_api["POST /flights/search"]
    hybrid_agent --> hybrid_api["POST /flights/hybrid-search"]
    policy_agent --> policy_api["POST /policies/search"]

    exact_api --> exact_sql["Exact Route & Price SQL"]
    hybrid_api --> hybrid_ret["BM25 + pgvector HNSW + RRF"]
    policy_api --> policy_ret["BM25 + pgvector HNSW + RRF + Optional CrossEncoder"]

    exact_sql --> db[("PostgreSQL + pgvector (flight_offers, destinations, policy_chunks)")]
    hybrid_ret --> db
    policy_ret --> db
```

## Setup

Use Python 3.11 or newer (3.12 recommended for the embedding dependencies),
and Docker Desktop with Linux containers enabled. From the project root in PowerShell:

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d --wait db
.\.venv\Scripts\python.exe -m scripts.seed
.\.venv\Scripts\python.exe -m scripts.generate_embeddings
```

The Python scripts load the project-root `.env`; existing process environment
variables take precedence. PostgreSQL is exposed on localhost only.
Initialization SQL runs when the database volume is first created. Editing
these files does not migrate an existing database.

### Docker (full stack)

Run PostgreSQL + pgvector, idempotent seeding/embedding bootstrap, and the FastAPI server together (requires Docker Desktop running):

```powershell
docker compose up -d --build
```

The API is available at `http://127.0.0.1:8000` (health check at `/health`). Subsequent starts skip seeding and embedding generation once data and embeddings exist. To force a full re-seed and re-embed:

```powershell
docker compose run --rm -e FORCE_SEED=1 seed
```

Run the interactive manager agent against the containerized API (reads LLM keys from `.env` or your environment):

```powershell
docker compose run --rm agent
```

Run one-shot exact or hybrid specialist queries inside the agent container:

```powershell
docker compose run --rm agent python -m flight_agents.exact_query --departure Athens --departure-type city --destination LHR --destination-type airport --max-price 300
docker compose run --rm agent python -m flight_agents.hybrid_query --departure Athens --departure-type city --max-price 300 --destination-description "Sunny beaches and ancient ruins"
```

Run the full test suite (including PostgreSQL/pgvector integration checks):

```powershell
docker compose run --rm tests
```

## Seed behavior

`scripts.seed` upserts 11 airports, 7 airlines, and 10 destinations. It deletes
all existing flight offers (including their itineraries and segments) and creates
1,000 synthetic offers in one transaction. Approximately half are round trips;
approximately 30% of itineraries have one connection. Durations and airline routes
are mock values, not real schedules. Flights depart over the following 180 days,
and return legs leave 3–14 days after arrival.

For repeatable offer contents and schedules, specify the same seed and start date:

```powershell
.\.venv\Scripts\python.exe -m scripts.seed --count 1000 --seed 42 --start-date 2026-10-04 --round-trip-ratio 0.5
```

Dates use midnight UTC; ISO timestamps must include a timezone. Without
`--start-date`, the generator uses today's midnight UTC. Generated IDs and
creation timestamps are not reproducible. A round-trip ratio of 0 generates
only one-way offers; 1 generates only round trips.

Destination upserts preserve embeddings when city, country, and description are
unchanged, and clear embeddings when any of those fields change. Run
`scripts.generate_embeddings` after seeding to populate or refresh them. It uses
`sentence-transformers/all-MiniLM-L6-v2`; the schema expects 384 dimensions.
The first embedding run downloads the model.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

PostgreSQL checks are skipped unless `FLIGHT_TEST_DATABASE_URL` points to a
test database. They create a temporary schema and roll it back after each test.
The test database user must be able to create schemas and the vector extension.

```powershell
$env:FLIGHT_TEST_DATABASE_URL = 'postgresql://flights:flights@127.0.0.1:5432/flights'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:FLIGHT_TEST_DATABASE_URL
```

## Flight search API

Start the API from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

`POST /flights/search` accepts exactly these three required criteria:

```json
{
  "departure": {"type": "city", "city": "Athens"},
  "destination": {"type": "airport", "airport_code": "LHR"},
  "max_price": 300
}
```

Either location can select a city or an airport. The explicit `type` prevents
ambiguous inputs. City names are trimmed and will match exactly without case
sensitivity; airport codes are trimmed and uppercased. All filters must match.
The price ceiling is inclusive, in EUR, and applies to the whole offer. Route
criteria describe the outbound journey's first origin and final destination,
including connecting flights. No departure-date filter is applied.

Pydantic validates requests and defines the response format. Unknown
fields, blank cities, malformed airport codes, and invalid prices produce HTTP
422. Valid searches return up to five offers sorted by total price ascending,
with offer ID breaking price ties. City inputs resolve to all airport codes for
that city using case-insensitive exact matching. Results contain complete outbound
and return itineraries, with segments in travel order. Unknown locations or no
matching offers return `{"offers": []}`. Database connection failures return HTTP 503.

Interactive documentation is at `http://127.0.0.1:8000/docs`; agents can read the
machine-readable contract at `http://127.0.0.1:8000/openapi.json`. The stable
operation ID is `search_flights`.

## Hybrid search API

`POST /flights/hybrid-search` accepts three required fields:

```json
{
  "departure": {"type": "airport", "airport_code": "ATH"},
  "max_price": 300,
  "destination_description": "A warm Mediterranean destination with beaches and historic towns"
}
```

Departure uses the same city/airport variants as strict search. The description
is trimmed, must contain 1–2,000 characters, and expresses destination preferences
for semantic matching. Price uses the same inclusive EUR ceiling and
validation as strict search. Unknown fields are rejected.

The endpoint defines Pydantic request/response schemas and OpenAPI operation
`hybrid_search_flights`. Invalid inputs return HTTP 422; valid inputs return HTTP
200 with up to 10 offers from the top RRF destinations. Each destination contributes
its cheapest qualifying offer; price ties use offer ID. Offers remain in RRF
relevance order and include full itineraries, destination ID, RRF score, and
BM25/HNSW source ranks. Unknown departures or no matches return `{"offers": []}`.
Database connection failures return HTTP 503. Run destination embedding generation
after seeding; the query model loads on first use and may download its weights.

The first hybrid service step is available as
`services.hybrid_search.resolve_departure_airport_codes(request.departure)`.
It resolves cities to all matching airport codes using a case-insensitive exact
database lookup, returning an empty list for unknown cities. Explicit airport
codes pass through without a database lookup. This helper shares the city
resolver used by strict search and is used by the hybrid endpoint.

## BM25 destination retrieval

`services.bm25.search_bm25_destinations(request.destination_description, limit=20)`
retrieves keyword candidates from PostgreSQL destinations. It scores the combined
city, country, and description text with BM25 (`k1=1.2`, `b=0.75`) using positive
Lucene-style IDF. Unicode word tokens are case-insensitive, query terms are
deduplicated, and no stemming or synonym expansion is performed.

Results contain destination ID, airport code, city, country, and BM25 score,
sorted by score descending and destination ID for ties. Only positive-score
destinations linked to an airport are returned. Empty queries or no keyword
matches produce an empty list. The default 20 candidates are for rank fusion,
not a final flight-offer limit.

This implementation loads and scores the complete destination corpus in Python
on each call, suitable for the current small seed dataset. It requires no new
PostgreSQL extension or embedding. HNSW retrieval is available separately below;
BM25 also accepts an eligible destination-ID set before its candidate limit,
while preserving full-corpus statistics. The hybrid endpoint uses this filtered ranking.

## HNSW destination retrieval

`services.hnsw.search_hnsw_destinations(description, departure_codes=["ATH"], max_price=300, limit=20)`
embeds the query with the same 384-dimensional model used by the seed script and
retrieves destinations using the existing cosine HNSW index. PostgreSQL's vector
extension must be version 0.8.0 or newer; the service checks this at runtime.

Departure, inclusive EUR price, valid destination embeddings, and outbound route
eligibility are applied inside the nearest-neighbor query before its LIMIT.
`hnsw.iterative_scan=strict_order`, `ef_search=80`, `max_scan_tuples=20000`, and
`scan_mem_multiplier=2` allow the scan to continue beyond its initial candidates.
These settings are local to the search transaction and caller settings are restored.
The planner may choose an exact scan for small tables.

If the approximate query returns fewer than the requested candidates, an exact
distance sort reruns the same filters. This prevents a scan-budget underfill from
being treated as no matches, at the cost of a potentially expensive fallback.
Fewer results are still valid when insufficient eligible destinations have nonzero
embeddings. Iterative scans do not remove dead index entries; normal database
vacuuming is still needed. Null and zero vectors cannot participate in cosine search.

Results contain destination ID, airport code, city, country, cosine distance, and
a similarity score (`1 - distance`). They are sorted by distance, then destination
ID. A full approximate result is not guaranteed to be the globally exact nearest
set. This retrieval is used by the hybrid endpoint before RRF fusion.

## Reciprocal rank fusion

`services.hybrid_search.search_hybrid_destinations(request)` resolves the departure,
retrieves up to 20 eligible candidates from each of BM25 and HNSW, and returns
up to 10 unique destinations ranked by equal-weight RRF. Both sources apply the
same outbound route and inclusive EUR price rules before their candidate limits.
BM25 can contribute valid destinations whose embeddings are missing.

`services.rrf.reciprocal_rank_fusion(bm25_matches, hnsw_matches)` is the standalone
fusion step. It uses one-based ranks and `sum(1 / (60 + rank))`, ignoring raw
BM25 and cosine score scales. Duplicate destination IDs are counted once per
source. Results are ordered by fused score descending, then destination ID,
and include the fused score and individual source ranks (`None` when absent).
The score is a ranking score, not a probability.

Fewer than 10 results are returned when the combined candidate lists contain
fewer qualifying destinations. These are destination candidates, not flight
offers. `services.hybrid_search.search_hybrid_flights(request)` additionally
retrieves the cheapest offer per ranked destination and returns the HTTP response
model used by `/flights/hybrid-search`. Offers and all their itinerary segments
are fetched in one query after candidate ranking.

## Exact query agent

`flight_agents.exact_query.create_exact_query_agent()` creates the exact-search
specialist using the OpenAI Agents SDK. Project agents live in `flight_agents`
to avoid shadowing the SDK's `agents` package.

Configure the hosted model provider in the project-root `.env`, then start the
flight API. `FLIGHT_API_BASE_URL` defaults to `http://127.0.0.1:8000`.

```powershell
.\.venv\Scripts\python.exe -m flight_agents.exact_query --departure Athens --departure-type city --destination LHR --destination-type airport --max-price 300
```

For programmatic use, pass the existing Pydantic `FlightSearchRequest` to
`await flight_agents.exact_query.run_exact_query(request)`. It returns a validated
`FlightSearchResponse`. Origin means departure; destination identifies where to fly.

The agent has one function tool, `search_exact_flights`, whose schema explicitly
distinguishes city names from airport codes. The tool validates the request and
POSTs to `/flights/search`; it does not access the database directly. The agent
requires a tool call and stops at its result, preserving the API's prices,
ordering, and full itineraries without an additional model-generated answer.
An empty API result stays empty; HTTP errors, timeouts, and malformed responses
raise errors rather than returning fabricated offers.

Agent tests use
the real SDK runner with a deterministic fake model and mocked HTTP transport;
they do not require a key or make paid OpenAI requests.


## Hybrid query agent

`flight_agents.hybrid_query.create_hybrid_query_agent()` creates the hybrid-search
specialist with the `search_hybrid_flights` function tool. It uses the same
API URL, OpenAI key, and optional model configuration as the exact agent.

```powershell
.\.venv\Scripts\python.exe -m flight_agents.hybrid_query --departure Athens --departure-type city --max-price 300 --destination-description "Sunny beaches and ancient ruins"
```

Pass a Pydantic `HybridFlightSearchRequest` to
`await flight_agents.hybrid_query.run_hybrid_query(request)` for programmatic use.
The tool validates departure, budget, and description, then POSTs to
`/flights/hybrid-search`. It returns a validated `HybridFlightSearchResponse`
with up to ten offers in the API's RRF relevance order, preserving scores,
source ranks, and full itineraries. It stops at the tool result without another
model turn. API errors propagate rather than becoming empty results.


## Manager agent

`flight_agents.manager.create_manager_agent()` creates the user-facing assistant.
It calls the exact specialist for a named destination and the hybrid specialist
for a destination description. It asks for missing departure, maximum EUR price,
or destination information before searching. The manager keeps control of the
conversation and presents the specialist results.

Run an interactive conversation with the existing OpenAI/API configuration:

```powershell
.\.venv\Scripts\python.exe -m flight_agents.manager
```

Type `exit` or `quit` to finish. The CLI retains conversation context in an
in-memory SDK session for the duration of the process. For programmatic use:

```python
import sys
from agents import SQLiteSession

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from flight_agents.manager import run_manager_query

session = SQLiteSession("my-flight-chat")
result = await run_manager_query("I want a beach destination", session=session)
print(result.final_output)  # May ask for departure and budget.
result = await run_manager_query("From Athens, up to 300 EUR", session=session)
print(result.final_output)
```

Reuse a separate session per user conversation. Each manager run uses
`max_turns=5`; each nested specialist run also has a five-turn ceiling. SDK turns
count model iterations within a run, not user messages, and nested runs have
separate limits. Reaching the limit raises `MaxTurnsExceeded`. Search failures
propagate; they are not reported as no matching flights. Routing and clarification
are model decisions guided by instructions. Tests exercise all specialist routes
(exact, hybrid, and policy QA), session history, clarification without API calls,
and the turn limit using fake models.

This follows the manager pattern in the
[official OpenAI documentation](https://developers.openai.com/api/docs/guides/agents/orchestration).

## Groq hosted model

The agents use Groq by default, so no model needs to be downloaded locally.
Create a key in the [Groq Console](https://console.groq.com), then add this to
the project-root `.env`:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_key
LLM_MODEL=openai/gpt-oss-20b
```

Groq is OpenAI-compatible and is configured through the SDK's Chat Completions
model path. The free tier has rate limits; a rate-limit response is shown in the
terminal log as an API/model error. To return to OpenAI, set
`LLM_PROVIDER=openai`, set `OPENAI_API_KEY`, and optionally set `LLM_MODEL`.


## Terminal logging

Logging is enabled automatically for both the agents and API. Each line includes
its timestamp, severity, and a JSON event. The agent terminal shows user messages,
model steps and token usage, selected specialists, tool arguments and outputs,
API endpoints, HTTP statuses and timings, complete offers, and run failures.
The API terminal shows requests (including validation failures), criteria,
resolved airports, hybrid candidate counts, RRF rankings, and returned offers.

For example, an exact search produces `manager.run.start`, `tool.start` with
`exact_flight_search`, the specialist's `search_exact_flights`, `api.call` with
`/flights/search`, `api.response`, `api.results`, and the manager's final output.
A clarification produces an agent output without an API call.

Output goes to the terminal's stderr; no log files are created. Optionally set
`FLIGHT_LOG_LEVEL=WARNING` to suppress routine events (default: `INFO`). Search
criteria and results are logged in full. API keys, authorization headers,
database connection strings, and hidden model reasoning are not logged.

## Evaluation

The zero-dependency evaluation suite under `evals/` benchmarks (1) deterministic
hybrid retrieval (BM25 vs HNSW vs Hybrid RRF) and (2) live manager-agent routing,
argument accuracy, offer/price faithfulness, latency, and token usage.

First seed the database with the reproducible dataset and generate embeddings:

```powershell
.\.venv\Scripts\python.exe -m scripts.seed --count 1000 --seed 42 --start-date 2026-10-04 --round-trip-ratio 0.5
.\.venv\Scripts\python.exe -m scripts.generate_embeddings
```

Run the deterministic retrieval eval (15 golden queries across `lexical`, `semantic`, and `mixed`):

```powershell
.\.venv\Scripts\python.exe -m evals.eval_retrieval --output evals/retrieval_results.json
```

Start the FastAPI server, then run the live manager agent eval (17 cases, sequential with Groq free-tier rate-limit delay and 429 retry/backoff):

```powershell
.\.venv\Scripts\python.exe -m evals.eval_agent --delay-seconds 6.5 --output evals/agent_results.json
```

To recompute metrics offline from saved traces without calling PostgreSQL or the LLM API:

```powershell
.\.venv\Scripts\python.exe -m evals.eval_retrieval --from-results evals/retrieval_results.json
.\.venv\Scripts\python.exe -m evals.eval_agent --from-results evals/agent_results.json
```

### Retrieval Eval

Seed command: `.\.venv\Scripts\python.exe -m scripts.seed --count 1000 --seed 42 --start-date 2026-10-04 --round-trip-ratio 0.5`

| Category | Cases | BM25 Hit@1 | BM25 Hit@3 | BM25 MRR | HNSW Hit@1 | HNSW Hit@3 | HNSW MRR | Hybrid Hit@1 | Hybrid Hit@3 | Hybrid MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lexical | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| semantic | 5 | 0.40 | 0.40 | 0.50 | 0.80 | 1.00 | 0.90 | 0.60 | 0.80 | 0.73 |
| mixed | 5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| **overall** | 15 | 0.80 | 0.80 | 0.83 | 0.93 | 1.00 | 0.97 | 0.87 | 0.93 | 0.91 |

### Manager Agent Eval

Provider: `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-20b` (`--delay-seconds 6.5`, 17/17 cases completed).

| Category | Cases | Routing Acc | Arg Acc | Faithfulness | Median Latency | p95 Latency | Total Tokens | LLM Requests | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exact | 5 | 100% | 100% | 100% | 1.89s | 6.87s | 16206 | 15 | 0 |
| hybrid | 4 | 100% | 100% | 100% | 34.35s | 76.70s | 23320 | 12 | 0 |
| clarify | 3 | 100% | n/a | n/a | 0.33s | 0.40s | 3131 | 3 | 0 |
| edge_empty | 2 | 50% | 50% | 100% | 0.91s | 1.08s | 4140 | 4 | 0 |
| multi_turn | 3 | 100% | 100% | 100% | 3.04s | 11.77s | 17829 | 12 | 0 |
| **overall** | 17 | 94% | 93% | 100% | 1.89s | 44.64s | 64626 | 46 | 0 |

*Notes:* `agent_edge_01` ("Atlantis") asked whether "Atlantis" was a city or IATA code instead of calling `exact_flight_search`, causing the single routing/arg miss. High `hybrid` latency reflects one-time embedding model loading on the first hybrid API call after container restart.

## Airline Policy RAG

Synthetic Markdown policy documents for all 7 seeded airlines (`A3`, `BA`, `AF`, `KL`, `LH`, `TK`, `IB`) live under `docs/policies/`. Each file carries a mock disclaimer, metadata (`Airline Code`, `Effective Date`), and structured `##` sections covering baggage, fares, changes/refunds, check-in deadlines, and disruptions.

### Schema & Ingestion

Fresh Docker volumes create `policy_documents` and `policy_chunks` (with `VECTOR(384)` and a cosine HNSW index) via `docker/init/002_schema.sql` and `003_indexes.sql`. For existing databases, `scripts.ingest_policies` runs idempotent `CREATE TABLE IF NOT EXISTS` / `CREATE INDEX IF NOT EXISTS` DDL automatically without touching flight offers.

```powershell
.\.venv\Scripts\python.exe -m scripts.ingest_policies
```

Re-running skips unchanged files via SHA-256 `content_hash`. Pass `--force` to force re-embedding.

### API & Reranking Trade-Offs

`POST /policies/search` (`operation_id="search_airline_policies"`) runs synchronous full-corpus BM25 + filtered pgvector HNSW + RRF in FastAPI's worker threadpool (returning HTTP 503 on database failures).

Set `POLICY_RERANK_ENABLED=true` to enable lazy-loaded CrossEncoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2`) over the top candidate pool (`POLICY_RERANK_CANDIDATES`, default `15`) with relevance floors `POLICY_MIN_RERANK_SCORE` (default `-2.0`), `POLICY_MIN_RRF_SCORE` (default `0.016`), and `POLICY_MIN_HNSW_SIMILARITY` (default `0.25`).

- **Latency trade-off:** `ms-marco-MiniLM-L6-v2` adds noticeable per-query CPU latency (typically a few hundred ms to >1s depending on CPU and candidate count) in exchange for higher precision on nuanced cross-airline clauses. Keep it disabled when low latency is critical.
- **Multilingual upgrade path:** For non-English queries, swap the reranker for a multilingual cross-encoder (e.g., `BAAI/bge-reranker-v2-m3` or `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) and a multilingual embedding model.

### Sample Combined Transcript

```text
You: Find the cheapest flight from Athens to London under 300 EUR.
Assistant: The cheapest option is Aegean Airlines flight A3600 (ATH -> LHR) for EUR 120.00.

You: What is that airline's Economy cabin baggage allowance?
Assistant: On Aegean Airlines, Economy passengers may bring one cabin bag up to 8 kg (56x45x25 cm) plus one small personal item [A3:Cabin Baggage].
```

### Policy RAG Evals

```powershell
# Deterministic retrieval eval (zero LLM calls)
.\.venv\Scripts\python.exe -m evals.eval_policy_retrieval --output evals/policy_retrieval_results.json
.\.venv\Scripts\python.exe -m evals.eval_policy_retrieval --with-rerank --output evals/policy_retrieval_rerank_results.json

# Live policy RAG agent eval (requires running API + LLM key)
.\.venv\Scripts\python.exe -m evals.eval_policy_rag --delay-seconds 6.5 --output evals/policy_rag_results.json

# Offline recomputation from saved traces
.\.venv\Scripts\python.exe -m evals.eval_policy_retrieval --from-results evals/policy_retrieval_results.json
.\.venv\Scripts\python.exe -m evals.eval_policy_rag --from-results evals/policy_rag_results.json
```

#### Policy Retrieval Eval

| Category | Cases | BM25 H@1 | BM25 H@5 | BM25 MRR | BM25 ms | HNSW H@1 | HNSW H@5 | HNSW MRR | HNSW ms | RRF H@1 | RRF H@5 | RRF MRR | RRF ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exact_clause | 5 | 0.80 | 1.00 | 0.87 | 3.6 | 1.00 | 1.00 | 1.00 | 31.2 | 0.80 | 1.00 | 0.90 | 34.9 |
| semantic | 5 | 0.60 | 1.00 | 0.80 | 2.1 | 1.00 | 1.00 | 1.00 | 26.7 | 1.00 | 1.00 | 1.00 | 28.9 |
| cross_airline | 5 | 1.00 | 1.00 | 1.00 | 1.9 | 0.80 | 1.00 | 0.90 | 23.5 | 1.00 | 1.00 | 1.00 | 25.4 |
| **overall** | 15 | 0.80 | 1.00 | 0.89 | 2.5 | 0.93 | 1.00 | 0.97 | 27.1 | 0.93 | 1.00 | 0.97 | 29.7 |

#### Policy RAG Agent Eval

Provider: `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-20b` (`--delay-seconds 6.5`; stopped early after **12/15** cases when Groq's free-tier daily limit of 100 requests/day was hit at `pol_rag_abs_02`).

| Category | Cases | Routing | Airline Filter | Citations | Abstention | Median Latency | p95 Latency | Tokens | Requests | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| direct_policy | 5 | 100% | 100% | 20% | n/a | 19.49s | 19.95s | 19493 | 20 | 0 |
| cross_airline | 3 | 100% | 100% | 33% | n/a | 19.85s | 20.02s | 12101 | 12 | 0 |
| multi_turn_combined | 3 | 67% | 67% | 33% | n/a | 33.02s | 34.55s | 28022 | 18 | 0 |
| abstention | 1 | 100% | 100% | n/a | 0% | 19.11s | 19.11s | 3115 | 4 | 0 |
| **overall** | 12 | 92% | 92% | 27% | 0% | 19.69s | 33.79s | 62731 | 54 | 0 |

*Notes:* Four cases (`pol_rag_dir_01..03`, `pol_rag_cross_02`) emitted fullwidth brackets `【CODE:Section】` instead of ASCII `[CODE:Section]`, `pol_rag_multi_03` used a non-breaking hyphen (`\u2011`) inside `[LH:Check‑In Deadlines]`, and two (`pol_rag_dir_04`, `pol_rag_cross_03`) omitted inline bracket citations. `pol_rag_multi_02` asked the user to pick between KL and TK instead of calling `airline_policy_qa`, and `pol_rag_abs_01` paraphrased the specialist's abstention without matching the scorer's exact phrase list (3 remaining abstention cases did not run due to the 100 RPD quota).
