from decimal import Decimal
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CityLocation(APIModel):
    type: Literal["city"] = Field(description="Select a city by its full name.")
    city: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] = Field(
        description="Exact city name, compared without case sensitivity; no fuzzy or semantic matching.",
        examples=["Athens", "London"],
    )


class AirportLocation(APIModel):
    type: Literal["airport"] = Field(description="Select one airport by its IATA code.")
    airport_code: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] = Field(
        description="Three-letter IATA airport code. Whitespace is trimmed and lowercase is accepted.",
        examples=["ATH", "LHR"],
    )

    @field_validator("airport_code", mode="before")
    @classmethod
    def normalize_airport_code(cls, value):
        return value.strip().upper() if isinstance(value, str) else value


Location = Annotated[CityLocation | AirportLocation, Field(discriminator="type")]
Price = Annotated[Decimal, Field(ge=0, max_digits=10, decimal_places=2, allow_inf_nan=False)]


class FlightSearchRequest(APIModel):
    departure: Location = Field(
        description="Origin of the outbound journey's first segment. A city selects its airports.",
    )
    destination: Location = Field(
        description="Destination of the outbound journey's last segment, including connecting flights.",
    )
    max_price: Price = Field(
        description="Inclusive maximum total offer price in EUR, with at most two decimal places. "
        "For round trips this covers the whole offer. Accepts a number or decimal string.",
        examples=[300, "300.00"],
    )
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "departure": {"type": "city", "city": "Athens"},
                    "destination": {"type": "airport", "airport_code": "LHR"},
                    "max_price": 300,
                },
            ],
        },
    )


class HybridFlightSearchRequest(APIModel):
    departure: Location = Field(
        description="Origin of the outbound journey's first segment. Select a city or an IATA airport code.",
    )
    max_price: Price = Field(
        description="Inclusive maximum total offer price in EUR, with at most two decimal places. "
        "For round trips this covers the whole offer. Accepts a number or decimal string.",
        examples=[300, "300.00"],
    )
    destination_description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000),
    ] = Field(
        description="Natural-language description of the desired destination for semantic matching, "
        "combined with the strict departure and price filters.",
        examples=["A warm Mediterranean destination with beaches and historic towns"],
    )
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{
            "departure": {"type": "airport", "airport_code": "ATH"},
            "max_price": 300,
            "destination_description": "A warm Mediterranean destination with beaches and historic towns",
        }]},
    )


class AirportSummary(APIModel):
    airport_code: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
    city: str


class FlightSegment(APIModel):
    origin: AirportSummary
    destination: AirportSummary
    airline_code: str
    flight_number: str
    departure_time: AwareDatetime = Field(description="ISO 8601 timestamp including timezone.")
    arrival_time: AwareDatetime = Field(description="ISO 8601 timestamp including timezone.")
    segment_order: int = Field(ge=1)


class FlightItinerary(APIModel):
    direction: Literal["outbound", "return"]
    segments: list[FlightSegment] = Field(min_length=1, description="Segments in travel order.")


class FlightOffer(APIModel):
    offer_id: int = Field(gt=0)
    price: Price = Field(description="Total offer price, serialized as a decimal string.")
    currency: Literal["EUR"]
    cabin: str
    available_seats: int = Field(ge=0)
    refundable: bool
    checked_baggage: bool
    itineraries: list[FlightItinerary] = Field(min_length=1)


class FlightSearchResponse(APIModel):
    offers: list[FlightOffer] = Field(
        max_length=5,
        description="Up to five matching offers ordered by ascending price, then offer ID; empty when there are no matches.",
    )


class HybridFlightOffer(FlightOffer):
    destination_id: int = Field(gt=0, description="Destination selected by BM25/HNSW rank fusion.")
    rrf_score: float = Field(gt=0, allow_inf_nan=False, description="Reciprocal rank fusion score; not a probability.")
    bm25_rank: int | None = Field(ge=1, description="One-based lexical rank, or null when absent.")
    hnsw_rank: int | None = Field(ge=1, description="One-based vector rank, or null when absent.")


class HybridFlightSearchResponse(APIModel):
    offers: list[HybridFlightOffer] = Field(
        max_length=10,
        description="Up to ten offers in RRF destination relevance order. Each destination contributes "
        "its cheapest qualifying offer; price ties use offer ID. Empty when there are no matches.",
    )


class APIError(APIModel):
    detail: str
