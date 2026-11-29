from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from apps.api.retrieval.candidates import ModalityCandidate
from packages.core.domain import QueryPlan

DEFAULT_SIGMA_MS = 10_000.0
DEFAULT_DEDUP_IOU = 0.65

DEFAULT_CONSTRAINT_WEIGHTS: dict[str, float] = {
    "vision": 0.35,
    "text": 0.30,
    "speech": 0.20,
    "ocr": 0.15,
    "audio": 0.15,
    "entity": 0.25,
}


@dataclass(frozen=True, slots=True)
class FusedCandidate:
    """Temporally fused candidate window with modality provenance and unchecked constraints."""

    video_id: UUID
    library_id: UUID
    event_id: UUID | None
    start_ms: int
    end_ms: int
    score: float
    level: str = "event"
    entity_ids: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    snippet: str = ""
    modality_scores: dict[str, float] = field(default_factory=dict)
    unchecked_constraints: tuple[str, ...] = ()


def temporal_distance_ms(
    a_start: int,
    a_end: int,
    b_start: int,
    b_end: int,
) -> float:
    """Return 0.0 if spans overlap, otherwise the millisecond gap between them."""
    if min(a_end, b_end) > max(a_start, b_start):
        return 0.0
    if a_end <= b_start:
        return float(b_start - a_end)
    return float(a_start - b_end)


def span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Compute 1-D temporal IoU between [a_start, a_end) and [b_start, b_end)."""
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    union = max(0, a_end - a_start) + max(0, b_end - b_start) - inter
    return inter / union if union > 0 else 0.0


def active_query_constraints(plan: QueryPlan) -> list[str]:
    """Identify which modality constraints the QueryPlan actively asks for."""
    constraints: list[str] = []
    if plan.visual.strip() or plan.visual_en.strip() or "vision" in plan.modalities:
        constraints.append("vision")
    if plan.speech.strip() or "text" in plan.modalities:
        constraints.append("text")
    if plan.speech.strip():
        constraints.append("speech")
    if plan.ocr.strip():
        constraints.append("ocr")
    if plan.audio.strip() or "audio" in plan.modalities:
        constraints.append("audio")
    if plan.entities:
        constraints.append("entity")
    return list(dict.fromkeys(constraints)) or ["vision", "text"]


def is_modality_available_on_video(
    modality: str,
    modality_flags: Mapping[str, Any] | None,
) -> bool:
    """Return whether `modality` is present on a video given `Video.modality_flags`."""
    if not modality_flags:
        return True
    if modality in {"audio", "speech"}:
        return bool(modality_flags.get("has_audio", True))
    if modality == "vision":
        return bool(modality_flags.get("has_video", True))
    if modality == "ocr":
        return bool(modality_flags.get("has_ocr", modality_flags.get("has_video", True)))
    return True


def _anchor_relation_multiplier(
    win_start: int,
    win_end: int,
    anchors: Sequence[ModalityCandidate],
    relation: str,
    *,
    sigma_ms: float,
) -> float:
    if not anchors or not relation:
        return 1.0
    rel = relation.strip().lower()
    best = 0.0
    for anc in anchors:
        if rel == "before" and win_end <= anc.start_ms:
            gap = float(anc.start_ms - win_end)
            best = max(best, math.exp(-(gap**2) / (2.0 * (sigma_ms * 3.0) ** 2)))
        elif rel == "after" and win_start >= anc.end_ms:
            gap = float(win_start - anc.end_ms)
            best = max(best, math.exp(-(gap**2) / (2.0 * (sigma_ms * 3.0) ** 2)))
        elif rel in {"during", "near"}:
            d = temporal_distance_ms(win_start, win_end, anc.start_ms, anc.end_ms)
            best = max(best, math.exp(-(d**2) / (2.0 * (sigma_ms * 2.0) ** 2)))
    return 0.5 + 0.5 * best


def fuse_candidates(
    candidates: Sequence[ModalityCandidate],
    plan: QueryPlan,
    *,
    video_modality_flags: Mapping[UUID, Mapping[str, Any]] | None = None,
    anchor_candidates: Sequence[ModalityCandidate] = (),
    weights: Mapping[str, float] | None = None,
    sigma_ms: float = DEFAULT_SIGMA_MS,
    dedup_iou: float = DEFAULT_DEDUP_IOU,
    limit: int = 50,
) -> list[FusedCandidate]:
    """Fuse multi-modal hits via Gaussian decay and per-video weight renormalization."""
    if not candidates:
        return []

    base_weights = dict(weights or DEFAULT_CONSTRAINT_WEIGHTS)
    query_constraints = active_query_constraints(plan)
    two_sigma_sq = 2.0 * max(1.0, sigma_ms) ** 2

    by_video: dict[UUID, list[ModalityCandidate]] = {}
    for cand in candidates:
        by_video.setdefault(cand.video_id, []).append(cand)

    anchors_by_video: dict[UUID, list[ModalityCandidate]] = {}
    for anc in anchor_candidates:
        anchors_by_video.setdefault(anc.video_id, []).append(anc)

    fused_all: list[FusedCandidate] = []
    for vid_id, vid_cands in by_video.items():
        v_flags = (video_modality_flags or {}).get(vid_id)
        available_constraints: list[str] = []
        unchecked_constraints: list[str] = []
        for c_mod in query_constraints:
            if is_modality_available_on_video(c_mod, v_flags):
                available_constraints.append(c_mod)
            else:
                unchecked_constraints.append(c_mod)

        if not available_constraints:
            available_constraints = list(query_constraints)

        raw_weight_sum = sum(base_weights.get(c, 0.2) for c in available_constraints)
        if raw_weight_sum <= 0.0:
            norm_weights = {c: 1.0 / len(available_constraints) for c in available_constraints}
        else:
            norm_weights = {
                c: base_weights.get(c, 0.2) / raw_weight_sum
                for c in available_constraints
            }

        by_mod: dict[str, list[ModalityCandidate]] = {}
        for h in vid_cands:
            by_mod.setdefault(h.modality, []).append(h)

        # Evaluate each distinct candidate span as a window w
        seen_windows: set[tuple[int, int, UUID | None]] = set()
        for win in vid_cands:
            w_key = (win.start_ms, win.end_ms, win.event_id)
            if w_key in seen_windows:
                continue
            seen_windows.add(w_key)

            total_score = 0.0
            mod_scores: dict[str, float] = {}
            for c_mod, lam in norm_weights.items():
                mod_hits = by_mod.get(c_mod)
                if not mod_hits and c_mod == "text":
                    mod_hits = by_mod.get("speech")
                if not mod_hits:
                    continue
                best_h = 0.0
                for h in mod_hits:
                    dist = temporal_distance_ms(
                        h.start_ms, h.end_ms, win.start_ms, win.end_ms
                    )
                    decayed = h.score * math.exp(-(dist * dist) / two_sigma_sq)
                    best_h = max(best_h, decayed)
                if best_h > 0.0:
                    mod_scores[c_mod] = round(best_h, 6)
                    total_score += lam * best_h

            total_score *= _anchor_relation_multiplier(
                win.start_ms,
                win.end_ms,
                anchors_by_video.get(vid_id, ()),
                plan.relation,
                sigma_ms=sigma_ms,
            )

            # Merge entity_ids, tags, and snippet from overlapping hits in the same video
            merged_entities: list[str] = list(win.entity_ids)
            merged_tags: list[str] = list(win.tags)
            best_snippet = win.snippet
            best_ev_id = win.event_id
            for h in vid_cands:
                if temporal_distance_ms(h.start_ms, h.end_ms, win.start_ms, win.end_ms) == 0.0:
                    merged_entities.extend(h.entity_ids)
                    merged_tags.extend(h.tags)
                    if not best_snippet and h.snippet:
                        best_snippet = h.snippet
                    if best_ev_id is None and h.event_id is not None:
                        best_ev_id = h.event_id

            fused_all.append(
                FusedCandidate(
                    video_id=vid_id,
                    library_id=win.library_id,
                    event_id=best_ev_id,
                    start_ms=win.start_ms,
                    end_ms=win.end_ms,
                    score=round(total_score, 6),
                    level=win.level,
                    entity_ids=tuple(sorted(set(merged_entities))),
                    tags=tuple(sorted(set(merged_tags))),
                    snippet=best_snippet,
                    modality_scores=mod_scores,
                    unchecked_constraints=tuple(unchecked_constraints),
                )
            )

    fused_all.sort(key=lambda item: item.score, reverse=True)

    # Deduplicate heavily overlapping candidate windows on the same video
    deduped: list[FusedCandidate] = []
    for fused_cand in fused_all:
        if any(
            kept.video_id == fused_cand.video_id
            and span_iou(
                kept.start_ms, kept.end_ms, fused_cand.start_ms, fused_cand.end_ms
            )
            >= dedup_iou
            for kept in deduped
        ):
            continue
        deduped.append(fused_cand)
        if len(deduped) >= limit:
            break

    return deduped


__all__ = [
    "DEFAULT_CONSTRAINT_WEIGHTS",
    "DEFAULT_DEDUP_IOU",
    "DEFAULT_SIGMA_MS",
    "FusedCandidate",
    "active_query_constraints",
    "fuse_candidates",
    "is_modality_available_on_video",
    "span_iou",
    "temporal_distance_ms",
]
