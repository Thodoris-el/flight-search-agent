import logging

from fastapi import APIRouter, HTTPException, status
from psycopg import InterfaceError, OperationalError

from api.schemas import APIError, FlightSearchRequest, FlightSearchResponse
from api.schemas import HybridFlightSearchRequest, HybridFlightSearchResponse
from scripts.observability import event
from services.flight_search import search_flights as find_flights
from services.hybrid_search import search_hybrid_flights as find_hybrid_flights


router = APIRouter(prefix="/flights", tags=["Flights"])


@router.post(
    "/search",
    operation_id="search_flights",
    summary="Search flight offers using exact locations and a maximum price",
    description=(
        "All three criteria are required and combined with AND. Select each location "
        "explicitly as a city or an IATA airport code. City names match without case "
        "sensitivity. Route filters apply to the outbound journey's first origin and "
        "final destination, so connections are allowed. The maximum price is inclusive "
        "and applies to the whole offer in EUR. No date filter is applied. "
        "Cities resolve to all matching airport codes. Returns up to five offers ordered "
        "by ascending price, then offer ID for ties. Unknown locations or no matches return an empty list."
    ),
    response_model=FlightSearchResponse,
    responses={
        503: {
            "model": APIError,
            "description": "The flight database is unavailable.",
        },
    },
)
def search_flights(criteria: FlightSearchRequest) -> FlightSearchResponse:
    """Run synchronous database work in FastAPI's worker thread pool."""
    try:
        event("search.criteria", search="find_flights", criteria=criteria.model_dump(mode="json"))
        result = find_flights(criteria)
        event(
            "search.results",
            search="find_flights",
            count=len(result.offers),
            offer_ids=[offer.offer_id for offer in result.offers],
        )
        event(
            "search.results.payload",
            level=logging.DEBUG,
            search="find_flights",
            result=result.model_dump(mode="json"),
        )
        return result
    except (OperationalError, InterfaceError) as error:
        event("search.database_unavailable", error_type=type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Flight database is unavailable.",
        ) from error


@router.post(
    "/hybrid-search",
    operation_id="hybrid_search_flights",
    summary="Search flights using departure, maximum price, and a destination description",
    description=(
        "Departure, max_price, and destination_description are required. Departure is an explicit "
        "city or three-letter IATA airport code. The inclusive maximum price is in EUR and applies "
        "to the whole offer. The description expresses destination preferences for semantic matching "
        "alongside the strict departure and price filters. BM25 and HNSW rankings are combined "
        "with RRF. Returns up to ten offers in destination relevance order, selecting the cheapest "
        "qualifying offer per destination and including full itineraries and source ranks."
    ),
    response_model=HybridFlightSearchResponse,
    responses={
        503: {
            "model": APIError,
            "description": "The flight database is unavailable.",
        },
    },
)
def hybrid_search_flights(criteria: HybridFlightSearchRequest) -> HybridFlightSearchResponse:
    """Run hybrid retrieval and offer hydration in FastAPI's worker thread pool."""
    try:
        event("search.criteria", search="find_hybrid_flights", criteria=criteria.model_dump(mode="json"))
        result = find_hybrid_flights(criteria)
        event(
            "search.results",
            search="find_hybrid_flights",
            count=len(result.offers),
            offer_ids=[offer.offer_id for offer in result.offers],
        )
        event(
            "search.results.payload",
            level=logging.DEBUG,
            search="find_hybrid_flights",
            result=result.model_dump(mode="json"),
        )
        return result
    except (OperationalError, InterfaceError) as error:
        event("search.database_unavailable", error_type=type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Flight database is unavailable.",
        ) from error
