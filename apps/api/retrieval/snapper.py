from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from uuid import UUID

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.retrieval.fusion import FusedCandidate
from apps.worker.stages._common import (
    cosine_similarity,
    load_stitched_visual_signals,
    mean_unit_vector,
    segment_frame_indices,
)
from apps.worker.stages.s0_proxy import CHUNK_OVERLAP_MS
from packages.core.db.models import ChunkState, Shot, Word
from packages.core.db.session import session_scope

DEFAULT_SNAP_PAD_MS = 5_000
DEFAULT_SHOT_SNAP_TOLERANCE_MS = 1_500
DEFAULT_SIGLIP_RUN_COSINE = 0.90
DEFAULT_WORD_PAD_MS = 200


def _tokenize_query(query: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[^\W_]+", query.lower())
        if len(tok) > 1
    }


def _contiguous_siglip_run(
    start_ms: int,
    end_ms: int,
    win_start: int,
    win_end: int,
    ts_arr: np.ndarray,
    unit_vecs: np.ndarray,
    *,
    cosine_threshold: float = DEFAULT_SIGLIP_RUN_COSINE,
) -> tuple[int, int] | None:
    if ts_arr.size == 0 or unit_vecs.shape[0] == 0:
        return None
    core_idx = segment_frame_indices(ts_arr, start_ms, end_ms)
    if core_idx.size == 0:
        return None
    core_vec = mean_unit_vector(unit_vecs, core_idx)
    if float(np.linalg.norm(core_vec)) <= 1e-12:
        return None

    left = int(core_idx[0])
    right = int(core_idx[-1])
    while left > 0:
        cand_ts = int(ts_arr[left - 1])
        if cand_ts < win_start:
            break
        if cosine_similarity(unit_vecs[left - 1], core_vec) < cosine_threshold:
            break
        left -= 1

    n_frames = len(ts_arr)
    while right + 1 < n_frames:
        cand_ts = int(ts_arr[right + 1])
        if cand_ts >= win_end:
            break
        if cosine_similarity(unit_vecs[right + 1], core_vec) < cosine_threshold:
            break
        right += 1

    run_start = max(win_start, int(ts_arr[left]))
    run_end = min(win_end, int(ts_arr[right]) + 1000)
    if run_end <= run_start:
        return None
    return run_start, run_end


def snap_bounds(
    start_ms: int,
    end_ms: int,
    *,
    duration_ms: int = 0,
    shot_cuts_ms: Sequence[int] = (),
    word_spans_ms: Sequence[tuple[int, int, str]] = (),
    query_tokens: set[str] | None = None,
    siglip_ts_ms: Sequence[int] = (),
    siglip_unit_vecs: np.ndarray | None = None,
    pad_ms: int = DEFAULT_SNAP_PAD_MS,
    shot_tolerance_ms: int = DEFAULT_SHOT_SNAP_TOLERANCE_MS,
    siglip_run_cosine: float = DEFAULT_SIGLIP_RUN_COSINE,
) -> tuple[int, int]:
    """Snap [start_ms, end_ms) inside event +/- 5s using words, SigLIP runs, and shot cuts."""
    s0 = max(0, int(start_ms))
    e0 = max(s0 + 1, int(end_ms))
    win_start = max(0, s0 - pad_ms)
    win_end = e0 + pad_ms
    if duration_ms > 0:
        win_end = min(duration_ms, win_end)

    snapped_s = s0
    snapped_e = e0

    # 1) Contiguous 1 fps SigLIP run inside [win_start, win_end]
    if siglip_unit_vecs is not None and len(siglip_ts_ms) > 0:
        ts_arr = np.asarray(siglip_ts_ms, dtype=np.int64)
        run = _contiguous_siglip_run(
            s0,
            e0,
            win_start,
            win_end,
            ts_arr,
            siglip_unit_vecs,
            cosine_threshold=siglip_run_cosine,
        )
        if run is not None:
            snapped_s, snapped_e = run

    # 2) Matching word timestamps inside [win_start, win_end]
    if word_spans_ms and query_tokens:
        matched_words = [
            (ws, we)
            for ws, we, wtxt in word_spans_ms
            if we > win_start
            and ws < win_end
            and wtxt.strip().lower() in query_tokens
        ]
        if matched_words:
            w_s = max(win_start, min(ws for ws, _ in matched_words) - DEFAULT_WORD_PAD_MS)
            w_e = min(win_end, max(we for _, we in matched_words) + DEFAULT_WORD_PAD_MS)
            if w_e > w_s:
                snapped_s = min(snapped_s, w_s) if abs(w_s - s0) <= pad_ms else snapped_s
                snapped_e = max(snapped_e, w_e) if abs(w_e - e0) <= pad_ms else snapped_e
                # Tighten if words fall inside a wider coarse window
                if w_s >= s0 and w_e <= e0 and (e0 - s0) > (w_e - w_s) * 2:
                    snapped_s, snapped_e = w_s, w_e

    # 3) Snap start/end to nearby shot cuts within [win_start, win_end]
    valid_cuts = [c for c in shot_cuts_ms if win_start <= c <= win_end]
    if valid_cuts:
        best_s_cut = min(valid_cuts, key=lambda c: abs(c - snapped_s))
        if abs(best_s_cut - snapped_s) <= shot_tolerance_ms and best_s_cut < snapped_e:
            snapped_s = best_s_cut
        best_e_cut = min(valid_cuts, key=lambda c: abs(c - snapped_e))
        if abs(best_e_cut - snapped_e) <= shot_tolerance_ms and best_e_cut > snapped_s:
            snapped_e = best_e_cut

    snapped_s = max(win_start, snapped_s)
    snapped_e = min(win_end, max(snapped_s + 1, snapped_e))
    return snapped_s, snapped_e


async def snap_fused_candidates(
    session_factory: async_sessionmaker[AsyncSession],
    candidates: Sequence[FusedCandidate],
    query: str,
    *,
    object_store: object | None = None,
    video_durations_ms: Mapping[UUID, int] | None = None,
    overlap_ms: int = CHUNK_OVERLAP_MS,
) -> list[FusedCandidate]:
    """Snap candidate windows against Postgres shots, word timestamps, and 1 fps SigLIP runs."""
    if not candidates:
        return []

    tokens = _tokenize_query(query)
    video_ids = sorted({c.video_id for c in candidates})
    min_ms = max(0, min(c.start_ms for c in candidates) - DEFAULT_SNAP_PAD_MS)
    max_ms = max(c.end_ms for c in candidates) + DEFAULT_SNAP_PAD_MS

    shots_by_vid: dict[UUID, list[int]] = {}
    words_by_vid: dict[UUID, list[tuple[int, int, str]]] = {}
    chunks_by_vid: dict[UUID, list[ChunkState]] = {}

    async with session_scope(session_factory) as session:
        shot_rows = list(
            (
                await session.scalars(
                    select(Shot).where(
                        Shot.video_id.in_(video_ids),
                        func.upper(Shot.span) >= min_ms,
                        func.lower(Shot.span) <= max_ms,
                    )
                )
            ).all()
        )
        for sh in shot_rows:
            cuts = shots_by_vid.setdefault(sh.video_id, [])
            if sh.span.lower is not None:
                cuts.append(int(sh.span.lower))
            if sh.span.upper is not None:
                cuts.append(int(sh.span.upper))

        if tokens:
            word_rows = list(
                (
                    await session.scalars(
                        select(Word).where(
                            Word.video_id.in_(video_ids),
                            func.upper(Word.span) >= min_ms,
                            func.lower(Word.span) <= max_ms,
                        )
                    )
                ).all()
            )
            for w in word_rows:
                words_by_vid.setdefault(w.video_id, []).append(
                    (
                        int(w.span.lower or 0),
                        int(w.span.upper or 0),
                        str(w.normalized_text or w.text),
                    )
                )

        if object_store is not None:
            s1a_rows = list(
                (
                    await session.scalars(
                        select(ChunkState).where(
                            ChunkState.video_id.in_(video_ids),
                            ChunkState.stage == "s1a_visual",
                            ChunkState.status == "done",
                        )
                    )
                ).all()
            )
            for ch in s1a_rows:
                chunks_by_vid.setdefault(ch.video_id, []).append(ch)

    siglip_by_vid: dict[UUID, tuple[list[int], np.ndarray]] = {}
    if object_store is not None:
        for vid_id, vid_chunks in chunks_by_vid.items():
            dur = (video_durations_ms or {}).get(vid_id, 0)
            try:
                ts_list, raw_vecs, _, _ = await load_stitched_visual_signals(
                    object_store, vid_id, vid_chunks, dur, overlap_ms
                )
            except FileNotFoundError:
                continue
            if raw_vecs.size > 0:
                f32 = raw_vecs.astype(np.float32)
                norms = np.maximum(np.linalg.norm(f32, axis=1, keepdims=True), 1e-12)
                siglip_by_vid[vid_id] = (ts_list, (f32 / norms).astype(np.float32))

    snapped_out: list[FusedCandidate] = []
    for cand in candidates:
        ts_list, unit_vecs = siglip_by_vid.get(cand.video_id, ([], np.empty((0, 1))))
        new_s, new_e = snap_bounds(
            cand.start_ms,
            cand.end_ms,
            duration_ms=(video_durations_ms or {}).get(cand.video_id, 0),
            shot_cuts_ms=shots_by_vid.get(cand.video_id, ()),
            word_spans_ms=words_by_vid.get(cand.video_id, ()),
            query_tokens=tokens,
            siglip_ts_ms=ts_list,
            siglip_unit_vecs=unit_vecs if unit_vecs.size > 0 else None,
        )
        snapped_out.append(
            FusedCandidate(
                video_id=cand.video_id,
                library_id=cand.library_id,
                event_id=cand.event_id,
                start_ms=new_s,
                end_ms=new_e,
                score=cand.score,
                level=cand.level,
                entity_ids=cand.entity_ids,
                tags=cand.tags,
                snippet=cand.snippet,
                modality_scores=cand.modality_scores,
                unchecked_constraints=cand.unchecked_constraints,
            )
        )
    return snapped_out


__all__ = [
    "DEFAULT_SHOT_SNAP_TOLERANCE_MS",
    "DEFAULT_SIGLIP_RUN_COSINE",
    "DEFAULT_SNAP_PAD_MS",
    "snap_bounds",
    "snap_fused_candidates",
]
