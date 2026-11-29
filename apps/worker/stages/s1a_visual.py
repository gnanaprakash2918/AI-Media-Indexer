from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.ocr_det import PaddleOCRDetAdapter
from apps.worker.adapters.siglip import SIGLIP_EMBED_DIM, SigLIPAdapter
from apps.worker.adapters.transnet import (
    TRANSNET_HEIGHT,
    TRANSNET_WIDTH,
    ShotBoundary,
    TransNetAdapter,
)
from apps.worker.stages._common import (
    chunk_ownership_window,
    maybe_enqueue_stage2,
    save_npy_bytes,
)
from apps.worker.stages.s0_proxy import CHUNK_OVERLAP_MS, StageObjectStore
from packages.core.db.models import ChunkState, Shot, Video, ms_range
from packages.core.db.repos.chunk_repo import mark_done
from packages.core.db.repos.timeline_repo import bulk_upsert


@dataclass(slots=True)
class VisualStageModels:
    """Loaded visual adapters shared across chunks in a stage drain."""

    siglip: SigLIPAdapter = field(default_factory=SigLIPAdapter)
    transnet: TransNetAdapter = field(default_factory=TransNetAdapter)
    ocr_det: PaddleOCRDetAdapter = field(default_factory=PaddleOCRDetAdapter)

    def load(self) -> VisualStageModels:
        self.siglip.load()
        self.transnet.load()
        self.ocr_det.load()
        return self

    def unload(self) -> None:
        self.siglip.unload()
        self.transnet.unload()
        self.ocr_det.unload()


@dataclass(frozen=True, slots=True)
class Stage1aResult:
    video_id: UUID
    chunk_idx: int
    frames_key: str
    signals_key: str
    frame_count: int
    shot_count: int
    enqueued_stage2: bool


def _frame_pts_ms(frame: Any, stream: Any, fallback_idx: int, fallback_fps: float) -> int:
    if frame.pts is not None and stream.time_base is not None:
        return max(0, round(float(frame.pts * stream.time_base) * 1000))
    if frame.dts is not None and stream.time_base is not None:
        return max(0, round(float(frame.dts * stream.time_base) * 1000))
    return round(fallback_idx * 1000.0 / max(1e-3, fallback_fps))


def decode_chunk_1fps_keyframes(
    video_path: Path,
    start_ms: int,
    end_ms: int,
) -> tuple[list[int], list[np.ndarray]]:
    """Decode exact 1 fps keyframes from proxy.mp4 via PyAV skip_frame='NONKEY' without JPEGs."""
    import av

    timestamps_ms: list[int] = []
    frames: list[np.ndarray] = []
    seen_seconds: set[int] = set()

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return [], []
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        fps = float(stream.average_rate) if stream.average_rate else 30.0

        if start_ms > 0 and stream.time_base is not None:
            seek_pts = int((start_ms / 1000.0) / float(stream.time_base))
            container.seek(max(0, seek_pts), stream=stream, backward=True, any_frame=False)

        for idx, frame in enumerate(container.decode(stream)):
            pts_ms = _frame_pts_ms(frame, stream, idx, fps)
            if pts_ms < start_ms:
                continue
            if end_ms > start_ms and pts_ms >= end_ms:
                break
            sec_bucket = pts_ms // 1000
            if sec_bucket in seen_seconds:
                continue
            seen_seconds.add(sec_bucket)
            timestamps_ms.append(pts_ms)
            frames.append(frame.to_ndarray(format="rgb24"))

    return timestamps_ms, frames


def decode_chunk_48x27_frames(
    video_path: Path,
    start_ms: int,
    end_ms: int,
) -> tuple[np.ndarray, float, int]:
    """Decode full-rate 48x27 RGB frames for TransNetV2 within [start_ms, end_ms)."""
    import av

    frames: list[np.ndarray] = []
    first_pts_ms = start_ms
    fps = 30.0

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return np.empty((0, TRANSNET_HEIGHT, TRANSNET_WIDTH, 3), dtype=np.uint8), fps, start_ms
        stream = container.streams.video[0]
        if stream.average_rate:
            fps = float(stream.average_rate)

        if start_ms > 0 and stream.time_base is not None:
            seek_pts = int((start_ms / 1000.0) / float(stream.time_base))
            container.seek(max(0, seek_pts), stream=stream, backward=True, any_frame=False)

        for idx, frame in enumerate(container.decode(stream)):
            pts_ms = _frame_pts_ms(frame, stream, idx, fps)
            if pts_ms < start_ms:
                continue
            if end_ms > start_ms and pts_ms >= end_ms:
                break
            if not frames:
                first_pts_ms = pts_ms
            frames.append(
                frame.to_ndarray(
                    width=TRANSNET_WIDTH,
                    height=TRANSNET_HEIGHT,
                    format="rgb24",
                )
            )

    if not frames:
        return np.empty((0, TRANSNET_HEIGHT, TRANSNET_WIDTH, 3), dtype=np.uint8), fps, first_pts_ms
    return np.stack(frames, axis=0), fps, first_pts_ms


def compute_motion_energy(frames: Sequence[np.ndarray]) -> list[float]:
    """Compute normalized [0, 1] mean absolute pixel difference between consecutive 1 fps frames."""
    if not frames:
        return []
    energies: list[float] = [0.0]
    prev = frames[0].astype(np.float32)
    for frame in frames[1:]:
        curr = frame.astype(np.float32)
        if curr.shape == prev.shape:
            diff = float(np.mean(np.abs(curr - prev)) / 255.0)
        else:
            diff = 1.0
        energies.append(round(diff, 6))
        prev = curr
    return energies


def _filter_owned_shots(
    shots: Sequence[ShotBoundary],
    owned_start_ms: int,
    owned_end_ms: int,
) -> list[ShotBoundary]:
    if owned_end_ms <= owned_start_ms:
        return []
    kept: list[ShotBoundary] = []
    for shot in shots:
        midpoint = (shot.start_ms + shot.end_ms) // 2
        if owned_start_ms <= midpoint < owned_end_ms:
            clipped_start = max(owned_start_ms, shot.start_ms)
            clipped_end = min(owned_end_ms, shot.end_ms)
            if clipped_end > clipped_start:
                kept.append(
                    ShotBoundary(
                        start_ms=clipped_start,
                        end_ms=clipped_end,
                        confidence=shot.confidence,
                        transition_type=shot.transition_type,
                    )
                )
    if not kept:
        kept.append(
            ShotBoundary(
                start_ms=owned_start_ms,
                end_ms=owned_end_ms,
                confidence=1.0,
                transition_type="cut",
            )
        )
    return kept


def _run_visual_inference_sync(
    proxy_path: Path,
    start_ms: int,
    end_ms: int,
    models: VisualStageModels,
) -> tuple[list[int], np.ndarray, list[float], list[list[dict[str, float]]], list[ShotBoundary]]:
    timestamps_ms, keyframes = decode_chunk_1fps_keyframes(proxy_path, start_ms, end_ms)
    if keyframes:
        embeddings = models.siglip.encode_images(keyframes)
        motion_energy = compute_motion_energy(keyframes)
        raw_boxes = models.ocr_det.detect_boxes_batch(keyframes)
        ocr_boxes = [
            [{"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2} for b in frame_boxes]
            for frame_boxes in raw_boxes
        ]
    else:
        embeddings = np.empty((0, SIGLIP_EMBED_DIM), dtype=np.float16)
        motion_energy = []
        ocr_boxes = []

    frames_48x27, fps, first_pts_ms = decode_chunk_48x27_frames(proxy_path, start_ms, end_ms)
    chunk_dur_ms = max(0, end_ms - first_pts_ms) if end_ms > first_pts_ms else None
    shots = models.transnet.detect_shots_from_frames(
        frames_48x27,
        fps=fps,
        offset_ms=first_pts_ms,
        duration_ms=chunk_dur_ms,
    )
    return timestamps_ms, embeddings, motion_energy, ocr_boxes, shots


async def run_stage1a_visual(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    chunk: ChunkState,
    *,
    models: VisualStageModels | None = None,
    local_proxy_path: Path | None = None,
    overlap_ms: int = CHUNK_OVERLAP_MS,
) -> Stage1aResult:
    """Execute Stage 1a visual pass for one chunk: 1 fps SigLIP/motion/OCR + 48x27 TransNetV2 shots."""
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")
    if not video.proxy_key:
        raise ValueError(f"Video {video_id} has no proxy_key; run Stage 0 first")

    start_ms = chunk.start_ms if chunk.start_ms is not None else 0
    end_ms = chunk.end_ms if chunk.end_ms is not None else video.duration_ms
    active_models = models or VisualStageModels()

    if local_proxy_path is not None:
        timestamps_ms, embeddings, motion_energy, ocr_boxes, raw_shots = await asyncio.to_thread(
            _run_visual_inference_sync, local_proxy_path, start_ms, end_ms, active_models
        )
    else:
        with tempfile.TemporaryDirectory(prefix=f"s1a_{video_id}_{chunk.chunk_idx}_") as tmp_dir:
            proxy_path = Path(tmp_dir) / "proxy.mp4"
            await object_store.get_file(video.proxy_key, proxy_path)
            timestamps_ms, embeddings, motion_energy, ocr_boxes, raw_shots = await asyncio.to_thread(
                _run_visual_inference_sync, proxy_path, start_ms, end_ms, active_models
            )

    prefix = f"videos/{video_id}/chunks/{chunk.chunk_idx}"
    frames_key = f"{prefix}/frames_1fps.npy"
    signals_key = f"{prefix}/visual_signals.json"

    await object_store.put_object(
        frames_key,
        save_npy_bytes(embeddings),
        content_type="application/octet-stream",
    )
    signals_payload = {
        "video_id": str(video_id),
        "chunk_idx": chunk.chunk_idx,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "timestamps_ms": timestamps_ms,
        "motion_energy": motion_energy,
        "ocr_boxes": ocr_boxes,
    }
    await object_store.put_object(
        signals_key,
        json.dumps(signals_payload).encode("utf-8"),
        content_type="application/json",
    )

    owned_start, owned_end = chunk_ownership_window(
        start_ms,
        end_ms,
        video.duration_ms,
        chunk.chunk_idx,
        overlap_ms,
    )
    owned_shots = _filter_owned_shots(raw_shots, owned_start, owned_end)

    await session.execute(
        delete(Shot).where(Shot.video_id == video_id, Shot.chunk_idx == chunk.chunk_idx)
    )
    if owned_shots:
        shot_rows = [
            {
                "video_id": video_id,
                "span": ms_range(s.start_ms, s.end_ms),
                "shot_idx": chunk.chunk_idx * 10_000 + local_idx,
                "transition_type": s.transition_type,
                "confidence": s.confidence,
                "chunk_idx": chunk.chunk_idx,
            }
            for local_idx, s in enumerate(owned_shots)
        ]
        await bulk_upsert(session, Shot, shot_rows)

    await mark_done(session, chunk.id)
    enqueued_s2 = await maybe_enqueue_stage2(
        session,
        video_id,
        stage_version=chunk.stage_version or "1",
        completing_chunk_ids={chunk.id},
    )
    return Stage1aResult(
        video_id=video_id,
        chunk_idx=chunk.chunk_idx,
        frames_key=frames_key,
        signals_key=signals_key,
        frame_count=len(timestamps_ms),
        shot_count=len(owned_shots),
        enqueued_stage2=enqueued_s2,
    )


__all__ = [
    "Stage1aResult",
    "VisualStageModels",
    "compute_motion_energy",
    "decode_chunk_1fps_keyframes",
    "decode_chunk_48x27_frames",
    "run_stage1a_visual",
]
