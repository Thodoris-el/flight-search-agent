"""Equal-weight reciprocal rank fusion for ranked retrieval lists."""

from dataclasses import dataclass
from typing import Any, Callable, Sequence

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


def fuse_ranked_lists(
    bm25_matches: Sequence[Any],
    hnsw_matches: Sequence[Any],
    *,
    id_fn: Callable[[Any], int],
    limit: int = 10,
    k: int = 60,
) -> list[tuple[int, Any, float, int | None, int | None]]:
    """Fuse two already-ranked lists with sum(1 / (k + one-based rank)).

    Returns tuples of ``(item_id, item, rrf_score, bm25_rank, hnsw_rank)``.
    Duplicates are deduplicated per source before assigning ranks; ties use
    ascending ``item_id``.
    """
    for name, value in (("limit", limit), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    documents: dict[int, Any] = {}
    ranks: dict[str, dict[int, int]] = {"bm25": {}, "hnsw": {}}
    scores: dict[int, float] = {}
    for source, matches in (("bm25", bm25_matches), ("hnsw", hnsw_matches)):
        unique: dict[int, Any] = {}
        for match in matches:
            unique.setdefault(id_fn(match), match)
        for rank, (item_id, match) in enumerate(unique.items(), 1):
            documents.setdefault(item_id, match)
            ranks[source][item_id] = rank
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    item_ids = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))[:limit]
    return [
        (
            item_id,
            documents[item_id],
            scores[item_id],
            ranks["bm25"].get(item_id),
            ranks["hnsw"].get(item_id),
        )
        for item_id in item_ids
    ]


def reciprocal_rank_fusion(
    bm25_matches: Sequence[BM25DestinationMatch],
    hnsw_matches: Sequence[HNSWDestinationMatch],
    *, limit: int = 10, k: int = 60,
) -> list[RRFDestinationMatch]:
    """Fuse already-ranked destination lists with sum(1 / (k + one-based rank))."""
    fused = fuse_ranked_lists(
        bm25_matches,
        hnsw_matches,
        id_fn=lambda match: match.destination_id,
        limit=limit,
        k=k,
    )
    return [
        RRFDestinationMatch(
            destination_id=destination_id,
            airport_code=item.airport_code,
            city=item.city,
            country=item.country,
            score=score,
            bm25_rank=bm25_rank,
            hnsw_rank=hnsw_rank,
        )
        for destination_id, item, score, bm25_rank, hnsw_rank in fused
    ]
