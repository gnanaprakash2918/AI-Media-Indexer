from __future__ import annotations

from collections.abc import Sequence

from packages.core.domain import SearchHit


def join_temporal_intervals(
    hits_a: Sequence[SearchHit],
    hits_b: Sequence[SearchHit],
    *,
    op: str,
    within_ms: int = 30_000,
) -> list[SearchHit]:
    """Filter/join clause A hits against clause B hits using temporal constraints."""
    if not hits_a or not hits_b:
        return []

    matched: list[SearchHit] = []
    for a in hits_a:
        best_b: SearchHit | None = None
        for b in hits_b:
            if a.video_id != b.video_id:
                continue
            if op == "before" and a.end_ms <= b.start_ms:
                best_b = b
                break
            if op == "after" and a.start_ms >= b.end_ms:
                best_b = b
                break
            if op == "within":
                dist = max(0, max(a.start_ms - b.end_ms, b.start_ms - a.end_ms))
                if dist <= within_ms:
                    best_b = b
                    break
        if best_b is not None:
            matched.append(
                a.model_copy(
                    update={
                        "score": round(a.score + 0.5 * best_b.score, 6),
                        "matched_modalities": sorted(set(a.matched_modalities) | {f"temporal_{op}"}),
                    }
                )
            )
    return sorted(matched, key=lambda h: h.score, reverse=True)


def snap_hit_to_words(
    hit: SearchHit,
    transcript_words: Sequence[dict[str, object]],
    query: str,
) -> SearchHit:
    """Tighten [start_ms, end_ms) to matching word timestamps when speech words match."""
    q_tokens = {w.strip('",.?').lower() for w in query.split() if len(w.strip('",.?')) >= 3}
    if not q_tokens or not transcript_words:
        return hit
    matching = [
        w
        for w in transcript_words
        if str(w.get("word", "")).strip('",.?').lower() in q_tokens
    ]
    if not matching:
        return hit
    s_ms = min(int(w["start_ms"]) for w in matching)
    e_ms = max(int(w["end_ms"]) for w in matching)
    if s_ms >= hit.start_ms and e_ms <= hit.end_ms and e_ms > s_ms:
        return hit.model_copy(update={"start_ms": max(0, s_ms - 250), "end_ms": e_ms + 250})
    return hit
