"""Optional compact JSON for ranked hits within one versioned media asset.

Transport the asset ID, version and timebase once in the enclosing response.
The list order encodes rank. An optional fourth integer links a related hit to
an earlier rank. No candidate is removed and the score is never rounded here.
"""

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Hit:
    start_ms: int
    end_ms: int
    score: float
    related_to: int | None = None


def _validate(hit: Hit, rank: int) -> None:
    if type(hit.start_ms) is not int or type(hit.end_ms) is not int:
        raise ValueError("Times must be integer milliseconds")
    if not 0 <= hit.start_ms < hit.end_ms:
        raise ValueError("Invalid half-open interval")
    if type(hit.score) not in (int, float) or not math.isfinite(hit.score):
        raise ValueError("Expected a finite score")
    if hit.related_to is not None and (
        type(hit.related_to) is not int or not 1 <= hit.related_to < rank
    ):
        raise ValueError("Related hits must point to an earlier one-based rank")


def link_overlaps(hits: list[Hit], threshold: float = 0.25) -> list[Hit]:
    """Label overlapping alternatives in a short ranked list. Preserve every row."""
    if not 0 < threshold <= 1:
        raise ValueError("Overlap threshold must be in (0, 1]")
    result = []
    leaders = []
    for rank, hit in enumerate(hits, 1):
        _validate(hit, rank)
        best = 0.0
        related = None
        for earlier, candidate in leaders:
            overlap = min(hit.end_ms, candidate.end_ms) - max(
                hit.start_ms, candidate.start_ms
            )
            shorter = min(
                hit.end_ms - hit.start_ms, candidate.end_ms - candidate.start_ms
            )
            fraction = overlap / shorter
            if fraction >= threshold and fraction > best:
                best = fraction
                related = earlier
        if related is None:
            leaders.append((rank, hit))
        result.append(replace(hit, related_to=related))
    return result


def pack(hits: list[Hit]) -> str:
    rows = []
    for rank, hit in enumerate(hits, 1):
        _validate(hit, rank)
        row = [hit.start_ms, hit.end_ms, hit.score]
        if hit.related_to is not None:
            row.append(hit.related_to)
        rows.append(row)
    return json.dumps(rows, separators=(",", ":"), allow_nan=False)


def unpack(payload: str) -> list[Hit]:
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise TypeError("Expected a ranked list")
    hits = []
    for rank, row in enumerate(rows, 1):
        if not isinstance(row, list) or len(row) not in (3, 4):
            raise ValueError("Invalid hit")
        if len(row) == 4 and row[3] is None:
            raise ValueError("Omit the last field for a primary hit")
        hit = Hit(*row)
        _validate(hit, rank)
        hits.append(hit)
    return hits


def preview_ranks(
    hits: Iterable[Hit], limit: int = 3, min_gap_ms: int = 4_000
) -> list[int]:
    """Return one-based ranks to preview within one asset, leaving all hits intact.

    Feed the full score-ordered list. Always keep the first hit. A new preview
    must clear the midpoint gap to every earlier choice. IDs and overlap links
    continue to refer to the original ranking.
    """
    return [rank for rank, _ in previews(hits, limit, min_gap_ms)]


def previews(
    hits: Iterable[Hit], limit: int = 3, min_gap_ms: int = 4_000
) -> Iterator[tuple[int, Hit]]:
    """Yield original ranks and hits, stopping once the requested page is full."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive integer preview limit")
    if type(min_gap_ms) is not int or min_gap_ms < 0:
        raise ValueError("Expected a nonnegative integer gap in milliseconds")
    centers = []
    for rank, hit in enumerate(hits, 1):
        _validate(hit, rank)
        # Doubled midpoint keeps half-millisecond positions exact.
        center = hit.start_ms + hit.end_ms
        if all(abs(center - other) >= 2 * min_gap_ms for other in centers):
            yield rank, hit
            centers.append(center)
            if len(centers) == limit:
                break
