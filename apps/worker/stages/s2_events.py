from __future__ import annotations

import asyncio
import io
import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from PIL import Image
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.stages._common import chunk_ownership_window, load_npy_bytes
from apps.worker.stages.s0_proxy import CHUNK_OVERLAP_MS, StageObjectStore
from packages.core.db.models import (
    AudioTag,
    ChunkState,
    Event,
    Shot,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    ms_range,
)
from packages.core.db.repos.timeline_repo import bulk_upsert

DEFAULT_VISUAL_WINDOW_MS = 60_000
DEFAULT_MIN_VISUAL_DIST = 0.02
DEFAULT_MOTION_IDLE_THRESHOLD = 0.005
DEFAULT_SNAP_WINDOW_MS = 1000
DEFAULT_MIN_EVENT_MS = 2000
DEFAULT_MAX_EVENT_MS = 60_000
DEFAULT_MERGE_COSINE_THRESHOLD = 0.95
DEFAULT_AUDIO_TAG_SHIFT_MIN_MS = 2000
DEFAULT_OCR_IOU_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class Stage2Result:
    video_id: UUID
    total_events: int
    active_events: int
    idle_events: int
    keyframe_count: int


def _box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (float(a["x2"]) - float(a["x1"])) * (float(a["y2"]) - float(a["y1"])))
    area_b = max(0.0, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_cosine_distances(vectors: np.ndarray) -> np.ndarray:
    """Compute d_t = 1 - cos(v_t, v_{t-1}) for 1 fps vectors (d_0 = 0.0)."""
    n = vectors.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    f32 = vectors.astype(np.float32)
    norms = np.maximum(np.linalg.norm(f32, axis=1, keepdims=True), 1e-12)
    unit = f32 / norms
    dists = np.zeros((n,), dtype=np.float32)
    if n > 1:
        sims = np.sum(unit[1:] * unit[:-1], axis=1)
        dists[1:] = np.clip(1.0 - sims, 0.0, 2.0)
    return dists


def flag_visual_change_points(
    timestamps_ms: Sequence[int],
    distances: np.ndarray,
    *,
    window_ms: int = DEFAULT_VISUAL_WINDOW_MS,
    mad_k: float = 3.0,
    min_dist: float = DEFAULT_MIN_VISUAL_DIST,
) -> list[int]:
    """Flag 1 fps timestamps where d_t > median_60s(d) + 3 * MAD_60s(d)."""
    n = len(timestamps_ms)
    if n < 2 or len(distances) != n:
        return []
    half_win = window_ms // 2
    ts_arr = np.asarray(timestamps_ms, dtype=np.int64)
    cuts: list[int] = []
    for t in range(1, n):
        t_ms = int(ts_arr[t])
        mask = (ts_arr >= t_ms - half_win) & (ts_arr <= t_ms + half_win)
        # Exclude index 0 dummy distance when window has other points
        if t > 0 and mask[0] and np.sum(mask) > 1:
            mask[0] = False
        win = distances[mask]
        med = float(np.median(win))
        mad = float(np.median(np.abs(win - med)))
        threshold = max(min_dist, med + mad_k * mad)
        if float(distances[t]) > threshold:
            cuts.append(t_ms)
    return cuts


def detect_new_ocr_boxes(
    timestamps_ms: Sequence[int],
    ocr_boxes: Sequence[Sequence[dict[str, float]]],
    *,
    iou_threshold: float = DEFAULT_OCR_IOU_THRESHOLD,
) -> tuple[list[int], list[bool]]:
    """Return cut timestamps and per-frame booleans where a new OCR box appears."""
    n = len(timestamps_ms)
    has_new_text = [False] * n
    cuts: list[int] = []
    prev_boxes: Sequence[dict[str, float]] = ()
    for idx in range(n):
        curr_boxes = ocr_boxes[idx] if idx < len(ocr_boxes) else ()
        is_new = False
        for box in curr_boxes:
            if not prev_boxes:
                is_new = True
                break
            max_iou = max(_box_iou(box, prev_box) for prev_box in prev_boxes)
            if max_iou < iou_threshold:
                is_new = True
                break
        if is_new:
            has_new_text[idx] = True
            cuts.append(int(timestamps_ms[idx]))
        prev_boxes = curr_boxes
    return cuts, has_new_text


def detect_audio_tag_shifts(
    audio_tags: Sequence[tuple[int, int, str]],
    *,
    min_shift_ms: int = DEFAULT_AUDIO_TAG_SHIFT_MIN_MS,
) -> list[int]:
    """Find cut timestamps where dominant audio tag shifts and persists for >= 2 seconds."""
    if not audio_tags:
        return []
    ordered = sorted(audio_tags, key=lambda x: (x[0], x[1]))
    # Merge adjacent spans with the same label into contiguous label runs
    runs: list[tuple[int, int, str]] = []
    for s_ms, e_ms, label in ordered:
        if e_ms <= s_ms:
            continue
        if runs and runs[-1][2] == label and s_ms <= runs[-1][1] + 500:
            prev_s, prev_e, prev_lbl = runs[-1]
            runs[-1] = (prev_s, max(prev_e, e_ms), prev_lbl)
        else:
            runs.append((s_ms, e_ms, label))

    cuts: list[int] = []
    prev_label: str | None = None
    for s_ms, e_ms, label in runs:
        if (e_ms - s_ms) >= min_shift_ms:
            if prev_label is not None and label != prev_label:
                cuts.append(s_ms)
            prev_label = label
    return cuts


def detect_motion_onset_cuts(
    timestamps_ms: Sequence[int],
    motion_energy: Sequence[float],
    *,
    idle_threshold: float = DEFAULT_MOTION_IDLE_THRESHOLD,
) -> list[int]:
    """Detect timestamps where motion transitions from idle (<= thresh) to active (> thresh)."""
    cuts: list[int] = []
    n = min(len(timestamps_ms), len(motion_energy))
    for i in range(1, n):
        if motion_energy[i - 1] <= idle_threshold and motion_energy[i] > idle_threshold:
            cuts.append(int(timestamps_ms[i]))
    return cuts


def _segment_frame_indices(
    ts_arr: np.ndarray, start_ms: int, end_ms: int
) -> np.ndarray:
    if ts_arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    idx = np.where((ts_arr >= start_ms) & (ts_arr < end_ms))[0]
    if idx.size == 0:
        mid = (start_ms + end_ms) // 2
        idx = np.asarray([int(np.argmin(np.abs(ts_arr - mid)))], dtype=np.int64)
    return idx


def _mean_unit_vector(unit_vectors: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if unit_vectors.shape[0] == 0 or indices.size == 0:
        return np.zeros((1,), dtype=np.float32)
    mean_v = unit_vectors[indices].mean(axis=0)
    norm = float(np.linalg.norm(mean_v))
    return (mean_v / norm).astype(np.float32) if norm > 1e-12 else mean_v.astype(np.float32)


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return min(a_end, b_end) > max(a_start, b_start)


def _speech_or_text_changes(
    seg_a: tuple[int, int],
    seg_b: tuple[int, int],
    transcript_spans: Sequence[tuple[int, int, str]],
    speaker_spans: Sequence[tuple[int, int, str]],
    timestamps_ms: Sequence[int],
    has_new_text: Sequence[bool],
) -> bool:
    a_s, a_e = seg_a
    b_s, b_e = seg_b

    speech_a = tuple(t for s, e, t in transcript_spans if _spans_overlap(a_s, a_e, s, e))
    speech_b = tuple(t for s, e, t in transcript_spans if _spans_overlap(b_s, b_e, s, e))
    if speech_a != speech_b:
        return True

    spk_a = {spk for s, e, spk in speaker_spans if _spans_overlap(a_s, a_e, s, e)}
    spk_b = {spk for s, e, spk in speaker_spans if _spans_overlap(b_s, b_e, s, e)}
    if spk_a != spk_b:
        return True

    for t_ms, is_new in zip(timestamps_ms, has_new_text, strict=False):
        if is_new and (b_s <= t_ms < b_e or abs(t_ms - b_s) <= 1000):
            return True

    return False


def segment_events_from_signals(
    *,
    duration_ms: int,
    timestamps_ms: Sequence[int],
    vectors: np.ndarray,
    motion_energy: Sequence[float],
    ocr_boxes: Sequence[Sequence[dict[str, float]]],
    shot_spans_ms: Sequence[tuple[int, int]],
    speaker_spans: Sequence[tuple[int, int, str]],
    transcript_spans: Sequence[tuple[int, int, str]],
    audio_tags: Sequence[tuple[int, int, str]],
    snap_window_ms: int = DEFAULT_SNAP_WINDOW_MS,
    min_event_ms: int = DEFAULT_MIN_EVENT_MS,
    max_event_ms: int = DEFAULT_MAX_EVENT_MS,
    merge_cosine_threshold: float = DEFAULT_MERGE_COSINE_THRESHOLD,
    motion_idle_threshold: float = DEFAULT_MOTION_IDLE_THRESHOLD,
    min_visual_dist: float = DEFAULT_MIN_VISUAL_DIST,
) -> list[dict[str, Any]]:
    """Run deterministic Stage 2 event segmentation from dense 1 fps and timeline signals."""
    if duration_ms <= 0:
        return []

    ts_list = [int(t) for t in timestamps_ms]
    ts_arr = np.asarray(ts_list, dtype=np.int64)
    f32 = vectors.astype(np.float32) if vectors.size else np.empty((0, 1), dtype=np.float32)
    if f32.shape[0] > 0:
        norms = np.maximum(np.linalg.norm(f32, axis=1, keepdims=True), 1e-12)
        unit_vecs = (f32 / norms).astype(np.float32)
    else:
        unit_vecs = f32

    distances = compute_cosine_distances(unit_vecs)
    visual_cuts = flag_visual_change_points(
        ts_list, distances, min_dist=min_visual_dist
    )
    ocr_cuts, has_new_text = detect_new_ocr_boxes(ts_list, ocr_boxes)
    audio_cuts = detect_audio_tag_shifts(audio_tags)
    motion_cuts = detect_motion_onset_cuts(
        ts_list, motion_energy, idle_threshold=motion_idle_threshold
    )

    shot_cuts_set: set[int] = set()
    for s_ms, e_ms in shot_spans_ms:
        if 0 < s_ms < duration_ms:
            shot_cuts_set.add(s_ms)
        if 0 < e_ms < duration_ms:
            shot_cuts_set.add(e_ms)
    shot_cuts = sorted(shot_cuts_set)

    raw_cuts: set[int] = {0, duration_ms}
    raw_cuts.update(shot_cuts)
    raw_cuts.update(c for c in visual_cuts if 0 < c < duration_ms)
    for s_ms, e_ms, _ in speaker_spans:
        if 0 < s_ms < duration_ms:
            raw_cuts.add(s_ms)
        if 0 < e_ms < duration_ms:
            raw_cuts.add(e_ms)
    raw_cuts.update(c for c in ocr_cuts if 0 < c < duration_ms)
    raw_cuts.update(c for c in audio_cuts if 0 < c < duration_ms)
    raw_cuts.update(c for c in motion_cuts if 0 < c < duration_ms)

    # 1) Snap interior boundaries within 1000 ms to shot cuts
    snapped: set[int] = {0, duration_ms}
    for cut in sorted(raw_cuts):
        if cut <= 0 or cut >= duration_ms:
            continue
        nearest_shot: int | None = None
        best_dist = snap_window_ms + 1
        for sc in shot_cuts:
            dist = abs(cut - sc)
            if dist <= snap_window_ms and dist < best_dist:
                best_dist = dist
                nearest_shot = sc
        snapped.add(nearest_shot if nearest_shot is not None else cut)

    boundaries = sorted(snapped)
    segments: list[tuple[int, int]] = [
        (boundaries[i], boundaries[i + 1])
        for i in range(len(boundaries) - 1)
        if boundaries[i + 1] > boundaries[i]
    ]
    if not segments:
        segments = [(0, duration_ms)]

    # 2) Merge < 2 s segments into more similar neighbour
    while len(segments) > 1:
        short_idx = next(
            (i for i, (s, e) in enumerate(segments) if (e - s) < min_event_ms),
            None,
        )
        if short_idx is None:
            break
        cur_vec = _mean_unit_vector(
            unit_vecs, _segment_frame_indices(ts_arr, *segments[short_idx])
        )
        if short_idx == 0:
            merge_left = False
        elif short_idx == len(segments) - 1:
            merge_left = True
        else:
            left_vec = _mean_unit_vector(
                unit_vecs, _segment_frame_indices(ts_arr, *segments[short_idx - 1])
            )
            right_vec = _mean_unit_vector(
                unit_vecs, _segment_frame_indices(ts_arr, *segments[short_idx + 1])
            )
            merge_left = _cosine_vec(cur_vec, left_vec) >= _cosine_vec(cur_vec, right_vec)

        if merge_left:
            s_prev, _ = segments[short_idx - 1]
            _, e_cur = segments[short_idx]
            segments[short_idx - 1 : short_idx + 1] = [(s_prev, e_cur)]
        else:
            s_cur, _ = segments[short_idx]
            _, e_next = segments[short_idx + 1]
            segments[short_idx : short_idx + 2] = [(s_cur, e_next)]

    # 3) Split > 60 s segments at max internal d_t
    split_segments: list[tuple[int, int]] = []
    queue = list(segments)
    while queue:
        s_ms, e_ms = queue.pop(0)
        if (e_ms - s_ms) <= max_event_ms:
            split_segments.append((s_ms, e_ms))
            continue

        pad = min(min_event_ms, (e_ms - s_ms) // 4)
        cand_idx = np.where((ts_arr > s_ms + pad) & (ts_arr < e_ms - pad))[0]
        if cand_idx.size == 0:
            cand_idx = np.where((ts_arr > s_ms) & (ts_arr < e_ms))[0]

        if cand_idx.size > 0 and distances.size == ts_arr.size:
            cand_d = distances[cand_idx]
            max_d = float(np.max(cand_d))
            best_mask = np.where(np.isclose(cand_d, max_d, atol=1e-6))[0]
            if best_mask.size > 1:
                mid = (s_ms + e_ms) / 2.0
                best_pos = min(
                    best_mask.tolist(),
                    key=lambda idx: abs(float(ts_arr[cand_idx[idx]]) - mid),
                )
                split_ms = int(ts_arr[cand_idx[best_pos]])
            else:
                split_ms = int(ts_arr[cand_idx[int(np.argmax(cand_d))]])
        else:
            split_ms = (s_ms + e_ms) // 2

        if split_ms <= s_ms or split_ms >= e_ms:
            split_ms = (s_ms + e_ms) // 2
        queue.insert(0, (split_ms, e_ms))
        queue.insert(0, (s_ms, split_ms))

    segments = split_segments

    # 4) Merge neighbours with mean vector cosine >= 0.95 unless speech/text changes
    merged = True
    while merged and len(segments) > 1:
        merged = False
        next_segments: list[tuple[int, int]] = [segments[0]]
        for seg in segments[1:]:
            prev = next_segments[-1]
            v_prev = _mean_unit_vector(
                unit_vecs, _segment_frame_indices(ts_arr, *prev)
            )
            v_cur = _mean_unit_vector(unit_vecs, _segment_frame_indices(ts_arr, *seg))
            if _cosine_vec(v_prev, v_cur) >= merge_cosine_threshold and not _speech_or_text_changes(
                prev,
                seg,
                transcript_spans,
                speaker_spans,
                ts_list,
                has_new_text,
            ):
                next_segments[-1] = (prev[0], seg[1])
                merged = True
            else:
                next_segments.append(seg)
        segments = next_segments

    # 5) Flag idle spans & select 1-4 keyframes via FPS + peak-motion second
    non_silence_audio = [
        (s, e, lbl) for s, e, lbl in audio_tags if lbl.strip().lower() != "silence"
    ]
    out: list[dict[str, Any]] = []
    for s_ms, e_ms in segments:
        f_idx = _segment_frame_indices(ts_arr, s_ms, e_ms)
        max_motion = (
            max((motion_energy[int(i)] for i in f_idx if int(i) < len(motion_energy)), default=0.0)
        )
        zero_motion = max_motion <= motion_idle_threshold
        has_speech = any(_spans_overlap(s_ms, e_ms, ts, te) for ts, te, _ in transcript_spans)
        has_speaker = any(_spans_overlap(s_ms, e_ms, ss, se) for ss, se, _ in speaker_spans)
        has_audio_tag = any(_spans_overlap(s_ms, e_ms, as_, ae) for as_, ae, _ in non_silence_audio)
        silent = not (has_speech or has_speaker or has_audio_tag)
        new_text = any(
            has_new_text[int(i)] for i in f_idx if int(i) < len(has_new_text)
        )
        is_idle = zero_motion and silent and (not new_text)

        keyframe_timestamps_ms: list[int] = []
        if not is_idle and f_idx.size > 0:
            idx_list = [int(i) for i in f_idx]
            if len(idx_list) <= 4:
                selected = idx_list
            else:
                peak_idx = max(
                    idx_list,
                    key=lambda i: motion_energy[i] if i < len(motion_energy) else 0.0,
                )
                selected = [peak_idx]
                remaining = [i for i in idx_list if i != peak_idx]
                while len(selected) < 4 and remaining:
                    best_cand = max(
                        remaining,
                        key=lambda cand: min(
                            1.0 - _cosine_vec(unit_vecs[cand], unit_vecs[sel])
                            for sel in selected
                        ),
                    )
                    selected.append(best_cand)
                    remaining.remove(best_cand)
                selected.sort()
            keyframe_timestamps_ms = [ts_list[i] for i in selected]

        out.append(
            {
                "start_ms": s_ms,
                "end_ms": e_ms,
                "is_idle": is_idle,
                "keyframe_timestamps_ms": keyframe_timestamps_ms,
            }
        )

    return out


def _extract_keyframes_webp_sync(
    proxy_path: Path,
    target_timestamps_ms: Sequence[int],
    *,
    quality: int = 80,
) -> dict[int, bytes]:
    """Decode requested keyframe timestamps from proxy.mp4 via PyAV and encode as WebP."""
    if not target_timestamps_ms:
        return {}
    import av

    remaining = sorted({int(t) for t in target_timestamps_ms})
    encoded: dict[int, bytes] = {}
    with av.open(str(proxy_path)) as container:
        if not container.streams.video:
            return {}
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        target_idx = 0
        for frame_idx, frame in enumerate(container.decode(stream)):
            if frame.pts is not None and stream.time_base is not None:
                pts_ms = max(0, round(float(frame.pts * stream.time_base) * 1000))
            else:
                pts_ms = round(frame_idx * 1000.0 / max(1e-3, fps))

            while target_idx < len(remaining) and abs(pts_ms - remaining[target_idx]) <= 500:
                ts_ms = remaining[target_idx]
                rgb = frame.to_ndarray(format="rgb24")
                buf = io.BytesIO()
                Image.fromarray(rgb, mode="RGB").save(buf, format="WEBP", quality=quality)
                encoded[ts_ms] = buf.getvalue()
                target_idx += 1

            while target_idx < len(remaining) and pts_ms > remaining[target_idx] + 500:
                target_idx += 1
            if target_idx >= len(remaining):
                break
    return encoded


def _best_overlapping_shot_id(
    start_ms: int,
    end_ms: int,
    shots: Sequence[Shot],
) -> UUID | None:
    best_overlap = 0
    best_id: UUID | None = None
    for shot in shots:
        s_low = int(shot.span.lower) if shot.span.lower is not None else 0
        s_high = int(shot.span.upper) if shot.span.upper is not None else 0
        overlap = min(end_ms, s_high) - max(start_ms, s_low)
        if overlap > best_overlap:
            best_overlap = overlap
            best_id = shot.id
    return best_id


async def _load_stitched_visual_signals(
    object_store: StageObjectStore,
    video_id: UUID,
    s1a_chunks: Sequence[ChunkState],
    duration_ms: int,
    overlap_ms: int,
) -> tuple[list[int], np.ndarray, list[float], list[list[dict[str, float]]]]:
    by_timestamp: dict[int, tuple[np.ndarray, float, list[dict[str, float]]]] = {}
    ordered_chunks = sorted(s1a_chunks, key=lambda c: c.chunk_idx)

    for chunk in ordered_chunks:
        prefix = f"videos/{video_id}/chunks/{chunk.chunk_idx}"
        vecs = load_npy_bytes(await object_store.get_object(f"{prefix}/frames_1fps.npy"))
        sig_raw = await object_store.get_object(f"{prefix}/visual_signals.json")
        sig = json.loads(sig_raw.decode("utf-8"))

        ts_list = sig.get("timestamps_ms") or []
        motions = sig.get("motion_energy") or []
        boxes = sig.get("ocr_boxes") or []

        c_start = chunk.start_ms if chunk.start_ms is not None else 0
        c_end = chunk.end_ms if chunk.end_ms is not None else duration_ms
        owned_start, owned_end = chunk_ownership_window(
            c_start, c_end, duration_ms, chunk.chunk_idx, overlap_ms
        )

        for i, ts_ms in enumerate(ts_list):
            t_int = int(ts_ms)
            vec = vecs[i] if i < len(vecs) else np.zeros((1152,), dtype=np.float16)
            mot = float(motions[i]) if i < len(motions) else 0.0
            bx = list(boxes[i]) if i < len(boxes) else []
            if t_int not in by_timestamp or (owned_start <= t_int < owned_end):
                by_timestamp[t_int] = (vec, mot, bx)

    if not by_timestamp:
        return [], np.empty((0, 1152), dtype=np.float16), [], []

    sorted_ts = sorted(by_timestamp.keys())
    vectors = np.stack([by_timestamp[t][0] for t in sorted_ts], axis=0)
    motion_energy = [by_timestamp[t][1] for t in sorted_ts]
    ocr_boxes = [by_timestamp[t][2] for t in sorted_ts]
    return sorted_ts, vectors, motion_energy, ocr_boxes


async def run_stage2_events(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    *,
    overlap_ms: int = CHUNK_OVERLAP_MS,
) -> Stage2Result:
    """Execute Stage 2 event segmentation once both s1a_visual and s1b_audio are done."""
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    stage_chunks = list(
        (
            await session.scalars(
                select(ChunkState).where(
                    ChunkState.video_id == video_id,
                    ChunkState.stage.in_(("s1a_visual", "s1b_audio")),
                )
            )
        ).all()
    )
    s1a_chunks = [c for c in stage_chunks if c.stage == "s1a_visual"]
    s1b_chunks = [c for c in stage_chunks if c.stage == "s1b_audio"]

    if not s1a_chunks or not all(c.status == "done" for c in s1a_chunks):
        raise RuntimeError(f"Cannot run s2_events for {video_id}: s1a_visual is not done")
    has_audio = bool((video.modality_flags or {}).get("has_audio", False))
    if s1b_chunks:
        if not all(c.status == "done" for c in s1b_chunks):
            raise RuntimeError(f"Cannot run s2_events for {video_id}: s1b_audio is not done")
    elif has_audio:
        raise RuntimeError(f"Cannot run s2_events for {video_id}: s1b_audio chunks missing")

    timestamps_ms, vectors, motion_energy, ocr_boxes = await _load_stitched_visual_signals(
        object_store, video_id, s1a_chunks, video.duration_ms, overlap_ms
    )

    shots = list(
        (
            await session.scalars(
                select(Shot).where(Shot.video_id == video_id).order_by(Shot.shot_idx.asc())
            )
        ).all()
    )
    shot_spans = [
        (int(s.span.lower or 0), int(s.span.upper or 0))
        for s in shots
        if s.span.upper is not None and s.span.lower is not None
    ]

    speaker_turns = list(
        (
            await session.scalars(
                select(SpeakerTurn).where(SpeakerTurn.video_id == video_id)
            )
        ).all()
    )
    speaker_spans = [
        (int(t.span.lower or 0), int(t.span.upper or 0), t.speaker_cluster_id)
        for t in speaker_turns
    ]

    transcripts = list(
        (
            await session.scalars(
                select(TranscriptSegment).where(TranscriptSegment.video_id == video_id)
            )
        ).all()
    )
    transcript_spans = [
        (int(tr.span.lower or 0), int(tr.span.upper or 0), tr.text.strip().lower())
        for tr in transcripts
    ]

    audio_tags = list(
        (
            await session.scalars(select(AudioTag).where(AudioTag.video_id == video_id))
        ).all()
    )
    audio_tag_spans = [
        (int(tag.span.lower or 0), int(tag.span.upper or 0), tag.label)
        for tag in audio_tags
    ]

    effective_duration_ms = video.duration_ms
    if effective_duration_ms <= 0 and timestamps_ms:
        effective_duration_ms = timestamps_ms[-1] + 1000

    segmented = segment_events_from_signals(
        duration_ms=effective_duration_ms,
        timestamps_ms=timestamps_ms,
        vectors=vectors,
        motion_energy=motion_energy,
        ocr_boxes=ocr_boxes,
        shot_spans_ms=shot_spans,
        speaker_spans=speaker_spans,
        transcript_spans=transcript_spans,
        audio_tags=audio_tag_spans,
    )

    needed_ts = sorted(
        {
            ts
            for ev in segmented
            if not ev["is_idle"]
            for ts in ev["keyframe_timestamps_ms"]
        }
    )
    encoded_webps: dict[int, bytes] = {}
    if needed_ts and video.proxy_key:
        with tempfile.TemporaryDirectory(prefix=f"s2_{video_id}_") as tmp_dir:
            proxy_path = Path(tmp_dir) / "proxy.mp4"
            await object_store.get_file(video.proxy_key, proxy_path)
            encoded_webps = await asyncio.to_thread(
                _extract_keyframes_webp_sync, proxy_path, needed_ts
            )

    await session.execute(delete(Event).where(Event.video_id == video_id))

    event_rows: list[dict[str, Any]] = []
    keyframe_count = 0
    active_count = 0
    idle_count = 0

    for event_idx, ev in enumerate(segmented):
        s_ms = int(ev["start_ms"])
        e_ms = int(ev["end_ms"])
        is_idle = bool(ev["is_idle"])
        kf_keys: list[str] = []

        if is_idle:
            idle_count += 1
        else:
            active_count += 1
            for kf_idx, ts_ms in enumerate(ev["keyframe_timestamps_ms"]):
                webp_bytes = encoded_webps.get(int(ts_ms))
                if webp_bytes is None:
                    continue
                kf_key = f"videos/{video_id}/events/{event_idx:06d}/kf_{kf_idx}.webp"
                await object_store.put_object(
                    kf_key, webp_bytes, content_type="image/webp"
                )
                kf_keys.append(kf_key)
                keyframe_count += 1

        event_rows.append(
            {
                "video_id": video_id,
                "shot_id": _best_overlapping_shot_id(s_ms, e_ms, shots),
                "span": ms_range(s_ms, e_ms),
                "event_idx": event_idx,
                "is_idle": is_idle,
                "keyframe_keys": kf_keys,
                "caption_json": {},
                "combined_text": "",
                "chunk_idx": 0,
            }
        )

    if event_rows:
        await bulk_upsert(session, Event, event_rows)

    await session.execute(
        update(Video).where(Video.id == video_id).values(status="segmented")
    )

    return Stage2Result(
        video_id=video_id,
        total_events=len(event_rows),
        active_events=active_count,
        idle_events=idle_count,
        keyframe_count=keyframe_count,
    )


__all__ = [
    "Stage2Result",
    "compute_cosine_distances",
    "detect_audio_tag_shifts",
    "detect_motion_onset_cuts",
    "detect_new_ocr_boxes",
    "flag_visual_change_points",
    "run_stage2_events",
    "segment_events_from_signals",
]
