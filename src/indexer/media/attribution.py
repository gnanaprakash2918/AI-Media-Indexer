from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Turn:
    revision: str
    epoch: int
    voice: str
    start: int
    end: int
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    """Internal output of an approved, calibrated audiovisual provider only."""

    turn: Turn
    faces: tuple[tuple[str, float, tuple[tuple[int, int], ...]], ...]
    start_sync_ms: float
    end_sync_ms: float
    overlap: bool = False
    dubbed: bool = False
    offscreen: bool = False


def attribute(turn: Turn, proof: Evidence | None, *, authorized: bool) -> tuple[str, str | None]:
    """Bind a decision to the exact reviewed turn. Overlap alone supplies no score."""
    unknown = ("unknown", None)
    if (
        authorized is not True
        or proof is None
        or proof.turn != turn
        or not turn.voice
        or not turn.revision
        or not 0 <= turn.start < turn.end
        or not all(isfinite(x) for x in (proof.start_sync_ms, proof.end_sync_ms))
    ):
        return unknown
    expected = set(turn.candidates)
    if (
        len(expected) != len(turn.candidates)
        or len(proof.faces) != len(expected)
        or {key for key, _, _ in proof.faces} != expected
        or "" in expected
    ):
        return unknown
    coverage = 1.0
    for _, score, spans in proof.faces:
        if not 0 <= score <= 1:
            return unknown
        covered, cursor = 0, turn.start
        for start, end in sorted(spans):
            if not turn.start <= start < end <= turn.end:
                return unknown
            covered += max(0, end - max(start, cursor))
            cursor = max(cursor, end)
        coverage = min(coverage, covered / (turn.end - turn.start))
    state = verdict(
        [score for _, score, _ in proof.faces],
        authorized=True,
        enumerated=True,
        coverage=coverage,
        sync_ms=max(abs(proof.start_sync_ms), abs(proof.end_sync_ms)),
        overlap=proof.overlap,
        dubbed=proof.dubbed,
        offscreen=proof.offscreen,
    )
    if state != "visible":
        return state, None
    return state, max(proof.faces, key=lambda row: row[1])[0]


def verdict(scores, *, authorized, enumerated, sync_ms, coverage, overlap, dubbed, offscreen=False):
    if not authorized or not enumerated or dubbed or not isfinite(sync_ms) or abs(sync_ms) > 80:
        return "unknown"
    if overlap:
        return "overlap"
    if not scores:
        return "offscreen" if offscreen else "unknown"
    if any(not 0 <= p <= 1 for p in scores) or not 0.95 <= coverage <= 1:
        return "unknown"
    best, second = sorted([*scores, 0], reverse=True)[:2]
    return "visible" if best >= 0.95 and best - second >= 0.2 and not offscreen else "unknown"
