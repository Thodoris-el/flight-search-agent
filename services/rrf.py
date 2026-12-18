"""Equal-weight reciprocal rank fusion for lexical and vector destinations."""

from dataclasses import dataclass
from typing import Sequence

from services.bm25 import BM25DestinationMatch
from services.hnsw import HNSWDestinationMatch


@dataclass(frozen=True)
class RRFDestinationMatch:
    destination_id: int
    airport_code: str
    city: str
    country: str
    score: float
    bm25_rank: int | None
    hnsw_rank: int | None


def reciprocal_rank_fusion(
    bm25_matches: Sequence[BM25DestinationMatch],
    hnsw_matches: Sequence[HNSWDestinationMatch],
    *, limit: int = 10, k: int = 60,
) -> list[RRFDestinationMatch]:
    """Fuse already-ranked lists with sum(1 / (k + one-based rank)).

    Raw scores do not affect fusion. Each destination contributes at most once
    per source; duplicates are removed before ranks are assigned. Destinations
    present in one source still qualify. Ties use ascending destination ID.
    """
    for name, value in (("limit", limit), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    documents = {}
    ranks = {"bm25": {}, "hnsw": {}}
    scores = {}
    for source, matches in (("bm25", bm25_matches), ("hnsw", hnsw_matches)):
        unique = {}
        for match in matches:
            unique.setdefault(match.destination_id, match)
        for rank, (destination_id, match) in enumerate(unique.items(), 1):
            documents.setdefault(destination_id, match)
            ranks[source][destination_id] = rank
            scores[destination_id] = scores.get(destination_id, 0.0) + 1.0 / (k + rank)
    destination_ids = sorted(scores, key=lambda destination_id: (-scores[destination_id], destination_id))[:limit]
    return [RRFDestinationMatch(
        destination_id=destination_id,
        airport_code=documents[destination_id].airport_code,
        city=documents[destination_id].city,
        country=documents[destination_id].country,
        score=scores[destination_id],
        bm25_rank=ranks["bm25"].get(destination_id),
        hnsw_rank=ranks["hnsw"].get(destination_id),
    ) for destination_id in destination_ids]
