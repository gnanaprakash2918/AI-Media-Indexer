from __future__ import annotations

import asyncio
import json
import math
import tempfile
import uuid
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.asr import ASR_SAMPLE_RATE, FasterWhisperASRAdapter
from apps.worker.adapters.audio_events import (
    CLAP_EMBED_DIM,
    AudioEventsAdapter,
    AudioEventsResult,
)
from apps.worker.adapters.diarizer import DiarizationResult, PyannoteDiarizerAdapter
from apps.worker.stages._common import (
    chunk_ownership_window,
    maybe_enqueue_stage2,
    save_npy_bytes,
)
from apps.worker.stages.s0_proxy import CHUNK_OVERLAP_MS, StageObjectStore
from packages.core.db.models import (
    AudioTag,
    ChunkState,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    Word,
    ms_range,
)
from packages.core.db.repos.chunk_repo import mark_done
from packages.core.db.repos.timeline_repo import bulk_upsert

DEFAULT_SPEAKER_SIMILARITY_THRESHOLD = 0.70


@dataclass(slots=True)
class AudioStageModels:
    """Loaded audio adapters shared across chunks in a stage drain."""

    asr: FasterWhisperASRAdapter = field(default_factory=FasterWhisperASRAdapter)
    diarizer: PyannoteDiarizerAdapter = field(default_factory=PyannoteDiarizerAdapter)
    audio_events: AudioEventsAdapter = field(default_factory=AudioEventsAdapter)

    def load(self) -> AudioStageModels:
        self.asr.load()
        self.diarizer.load()
        self.audio_events.load()
        return self

    def unload(self) -> None:
        self.asr.unload()
        self.diarizer.unload()
        self.audio_events.unload()


@dataclass(frozen=True, slots=True)
class Stage1bResult:
    video_id: UUID
    chunk_idx: int
    has_audio: bool
    transcript_count: int
    word_count: int
    speaker_turn_count: int
    audio_tag_count: int
    clap_key: str
    signals_key: str
    enqueued_stage2: bool


def slice_wav_16k(wav_path: Path, start_ms: int, end_ms: int) -> tuple[np.ndarray, int]:
    """Slice a PCM WAV file to [start_ms, end_ms) as 16 kHz mono float32 waveform."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        total_frames = wf.getnframes()

        if sample_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sample_width={sample_width}")
        if total_frames == 0 or sample_rate <= 0:
            return np.empty((0,), dtype=np.float32), ASR_SAMPLE_RATE

        start_frame = max(0, min(total_frames, round(start_ms * sample_rate / 1000.0)))
        if end_ms > start_ms:
            end_frame = max(
                start_frame, min(total_frames, round(end_ms * sample_rate / 1000.0))
            )
        else:
            end_frame = total_frames

        wf.setpos(start_frame)
        raw = wf.readframes(max(0, end_frame - start_frame))

    if not raw:
        return np.empty((0,), dtype=np.float32), ASR_SAMPLE_RATE

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)

    if sample_rate != ASR_SAMPLE_RATE and pcm.size > 0:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        gcd = math.gcd(ASR_SAMPLE_RATE, sample_rate)
        pcm = resample_poly(pcm, ASR_SAMPLE_RATE // gcd, sample_rate // gcd).astype(
            np.float32
        )

    return pcm, ASR_SAMPLE_RATE


def is_audio_silent(
    waveform: np.ndarray,
    *,
    rms_threshold: float = 1e-4,
    peak_threshold: float = 5e-4,
) -> bool:
    """Return True if a mono float32 waveform has no meaningful signal."""
    if waveform.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    peak = float(np.max(np.abs(waveform)))
    return rms < rms_threshold and peak < peak_threshold


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-12 else vec.astype(np.float32)


def _best_overlapping_speaker(
    start_ms: int,
    end_ms: int,
    turns: Sequence[tuple[int, int, str, UUID | None]],
) -> tuple[str | None, UUID | None]:
    best_overlap = 0
    best_label: str | None = None
    best_voice_id: UUID | None = None
    for t_start, t_end, label, v_id in turns:
        overlap = min(end_ms, t_end) - max(start_ms, t_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label
            best_voice_id = v_id
    return best_label, best_voice_id


def _run_audio_inference_sync(
    waveform: np.ndarray,
    start_ms: int,
    models: AudioStageModels,
) -> tuple[list[dict[str, Any]], DiarizationResult, AudioEventsResult]:
    asr_segments = models.asr.transcribe_audio(waveform, offset_ms=start_ms)
    diar_result = models.diarizer.diarize_audio(
        waveform, sample_rate=ASR_SAMPLE_RATE, offset_ms=start_ms
    )
    events_result = models.audio_events.analyze_waveform(
        waveform, sample_rate=ASR_SAMPLE_RATE, offset_ms=start_ms
    )
    return asr_segments, diar_result, events_result


async def _link_and_upsert_voices(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    chunk_idx: int,
    diar_result: DiarizationResult,
    *,
    similarity_threshold: float,
) -> dict[str, tuple[str, UUID]]:
    """Link local chunk speakers to global Voice clusters via centroid cosine similarity."""
    existing_voices = list(
        (
            await session.scalars(
                select(Voice)
                .where(Voice.video_id == video_id)
                .order_by(Voice.created_at.asc(), Voice.speaker_cluster_id.asc())
            )
        ).all()
    )

    # Track mutable cluster state for matching multiple local speakers within the same chunk
    clusters: list[dict[str, Any]] = []
    for voice in existing_voices:
        raw_cent = (voice.metadata_json or {}).get("centroid")
        cent_arr = np.asarray(raw_cent, dtype=np.float32) if raw_cent is not None else None
        clusters.append(
            {
                "voice_id": voice.id,
                "cluster_id": voice.speaker_cluster_id,
                "centroid": _l2_norm(cent_arr) if cent_arr is not None and cent_arr.size > 0 else None,
                "count": int((voice.metadata_json or {}).get("chunk_count", 1)),
                "start_ms": int(voice.span.lower) if voice.span.lower is not None else 0,
                "end_ms": int(voice.span.upper) if voice.span.upper is not None else 0,
            }
        )

    turns_by_label: dict[str, list[tuple[int, int]]] = {}
    for turn in diar_result.turns:
        turns_by_label.setdefault(turn.speaker_label, []).append((turn.start_ms, turn.end_ms))

    all_local_labels = sorted(set(turns_by_label.keys()) | set(diar_result.centroids.keys()))
    mapping: dict[str, tuple[str, UUID]] = {}

    for local_label in all_local_labels:
        local_spans = turns_by_label.get(local_label, [])
        span_start = min((s for s, _ in local_spans), default=0)
        span_end = max((e for _, e in local_spans), default=span_start)
        local_centroid = diar_result.centroids.get(local_label)

        best_cluster: dict[str, Any] | None = None
        best_sim = -1.0
        if local_centroid is not None and local_centroid.size > 0:
            norm_local = _l2_norm(local_centroid)
            for cluster in clusters:
                c_vec = cluster["centroid"]
                if c_vec is None or c_vec.shape != norm_local.shape:
                    continue
                sim = _cosine_sim(norm_local, c_vec)
                if sim >= similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_cluster = cluster

        if best_cluster is not None and local_centroid is not None:
            cnt = best_cluster["count"]
            updated_cent = _l2_norm(
                (best_cluster["centroid"] * cnt + _l2_norm(local_centroid)) / (cnt + 1)
            )
            best_cluster["centroid"] = updated_cent
            best_cluster["count"] = cnt + 1
            best_cluster["start_ms"] = min(best_cluster["start_ms"], span_start)
            best_cluster["end_ms"] = max(best_cluster["end_ms"], span_end)
            cluster_id = str(best_cluster["cluster_id"])
            voice_id = best_cluster["voice_id"]
            emb_key = f"videos/{video_id}/voices/{cluster_id}.npy"

            await object_store.put_object(
                emb_key,
                save_npy_bytes(updated_cent),
                content_type="application/octet-stream",
            )
            await session.execute(
                update(Voice)
                .where(Voice.id == voice_id)
                .values(
                    span=ms_range(best_cluster["start_ms"], best_cluster["end_ms"]),
                    embedding_ref=emb_key,
                    metadata_json={
                        "centroid": updated_cent.tolist(),
                        "chunk_count": best_cluster["count"],
                    },
                )
            )
            mapping[local_label] = (cluster_id, voice_id)
        else:
            cluster_id = f"spk_{len(clusters):03d}"
            voice_id = uuid.uuid4()
            emb_key = f"videos/{video_id}/voices/{cluster_id}.npy"
            norm_cent = (
                _l2_norm(local_centroid)
                if local_centroid is not None and local_centroid.size > 0
                else None
            )
            if norm_cent is not None:
                await object_store.put_object(
                    emb_key,
                    save_npy_bytes(norm_cent),
                    content_type="application/octet-stream",
                )
            meta = (
                {"centroid": norm_cent.tolist(), "chunk_count": 1}
                if norm_cent is not None
                else {"chunk_count": 1, "source_chunk": chunk_idx}
            )
            await bulk_upsert(
                session,
                Voice,
                [
                    {
                        "id": voice_id,
                        "video_id": video_id,
                        "span": ms_range(span_start, span_end),
                        "speaker_cluster_id": cluster_id,
                        "embedding_ref": emb_key if norm_cent is not None else None,
                        "metadata_json": meta,
                    }
                ],
            )
            clusters.append(
                {
                    "voice_id": voice_id,
                    "cluster_id": cluster_id,
                    "centroid": norm_cent,
                    "count": 1,
                    "start_ms": span_start,
                    "end_ms": span_end,
                }
            )
            mapping[local_label] = (cluster_id, voice_id)

    return mapping


async def _clear_chunk_audio_rows(
    session: AsyncSession, video_id: UUID, chunk_idx: int
) -> None:
    await session.execute(
        delete(Word).where(Word.video_id == video_id, Word.chunk_idx == chunk_idx)
    )
    await session.execute(
        delete(TranscriptSegment).where(
            TranscriptSegment.video_id == video_id,
            TranscriptSegment.chunk_idx == chunk_idx,
        )
    )
    await session.execute(
        delete(SpeakerTurn).where(
            SpeakerTurn.video_id == video_id, SpeakerTurn.chunk_idx == chunk_idx
        )
    )
    await session.execute(
        delete(AudioTag).where(
            AudioTag.video_id == video_id, AudioTag.chunk_idx == chunk_idx
        )
    )


async def run_stage1b_audio(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    chunk: ChunkState,
    *,
    models: AudioStageModels | None = None,
    local_wav_path: Path | None = None,
    overlap_ms: int = CHUNK_OVERLAP_MS,
    speaker_similarity_threshold: float = DEFAULT_SPEAKER_SIMILARITY_THRESHOLD,
) -> Stage1bResult:
    """Execute Stage 1b audio pass for one chunk: ASR, diarization + voice linking, AST/CLAP."""
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    start_ms = chunk.start_ms if chunk.start_ms is not None else 0
    end_ms = chunk.end_ms if chunk.end_ms is not None else video.duration_ms
    prefix = f"videos/{video_id}/chunks/{chunk.chunk_idx}"
    clap_key = f"{prefix}/audio_clap.npy"
    signals_key = f"{prefix}/audio_signals.json"

    await _clear_chunk_audio_rows(session, video_id, chunk.chunk_idx)

    waveform = np.empty((0,), dtype=np.float32)
    if video.wav_key:
        if local_wav_path is not None and local_wav_path.is_file():
            waveform, _ = await asyncio.to_thread(
                slice_wav_16k, local_wav_path, start_ms, end_ms
            )
        else:
            with tempfile.TemporaryDirectory(
                prefix=f"s1b_{video_id}_{chunk.chunk_idx}_"
            ) as tmp_dir:
                wav_path = Path(tmp_dir) / "audio.wav"
                await object_store.get_file(video.wav_key, wav_path)
                waveform, _ = await asyncio.to_thread(
                    slice_wav_16k, wav_path, start_ms, end_ms
                )

    chunk_silent = (not video.wav_key) or is_audio_silent(waveform)
    flags = dict(video.modality_flags or {})
    chunk_active_map = dict(flags.get("chunk_audio_active") or {})
    chunk_active_map[str(chunk.chunk_idx)] = not chunk_silent
    flags["chunk_audio_active"] = chunk_active_map
    if not video.wav_key:
        flags["has_audio"] = False
    elif not chunk_silent:
        flags["has_audio"] = True
    elif not any(chunk_active_map.values()):
        flags["has_audio"] = False

    await session.execute(
        update(Video).where(Video.id == video_id).values(modality_flags=flags)
    )

    if chunk_silent:
        await object_store.put_object(
            clap_key,
            save_npy_bytes(np.empty((0, CLAP_EMBED_DIM), dtype=np.float16)),
            content_type="application/octet-stream",
        )
        await object_store.put_object(
            signals_key,
            json.dumps(
                {
                    "video_id": str(video_id),
                    "chunk_idx": chunk.chunk_idx,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "has_audio": False,
                    "window_spans_ms": [],
                    "tags": [],
                }
            ).encode("utf-8"),
            content_type="application/json",
        )
        await mark_done(session, chunk.id)
        enqueued_s2 = await maybe_enqueue_stage2(
            session,
            video_id,
            stage_version=chunk.stage_version or "1",
            completing_chunk_ids={chunk.id},
        )
        return Stage1bResult(
            video_id=video_id,
            chunk_idx=chunk.chunk_idx,
            has_audio=False,
            transcript_count=0,
            word_count=0,
            speaker_turn_count=0,
            audio_tag_count=0,
            clap_key=clap_key,
            signals_key=signals_key,
            enqueued_stage2=enqueued_s2,
        )

    active_models = models or AudioStageModels()
    asr_segments, diar_result, events_result = await asyncio.to_thread(
        _run_audio_inference_sync, waveform, start_ms, active_models
    )

    await object_store.put_object(
        clap_key,
        save_npy_bytes(events_result.embeddings),
        content_type="application/octet-stream",
    )
    await object_store.put_object(
        signals_key,
        json.dumps(
            {
                "video_id": str(video_id),
                "chunk_idx": chunk.chunk_idx,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "has_audio": True,
                "window_spans_ms": [list(s) for s in events_result.window_spans_ms],
                "tags": [
                    {
                        "start_ms": t.start_ms,
                        "end_ms": t.end_ms,
                        "label": t.label,
                        "category": t.category,
                        "confidence": t.confidence,
                    }
                    for t in events_result.tags
                ],
            }
        ).encode("utf-8"),
        content_type="application/json",
    )

    owned_start, owned_end = chunk_ownership_window(
        start_ms,
        end_ms,
        video.duration_ms,
        chunk.chunk_idx,
        overlap_ms,
    )

    speaker_map = await _link_and_upsert_voices(
        session,
        object_store,
        video_id,
        chunk.chunk_idx,
        diar_result,
        similarity_threshold=speaker_similarity_threshold,
    )

    turn_rows: list[dict[str, Any]] = []
    aligned_turns: list[tuple[int, int, str, UUID | None]] = []
    for turn in diar_result.turns:
        mid = (turn.start_ms + turn.end_ms) // 2
        if not (owned_start <= mid < owned_end):
            continue
        cluster_id, voice_id = speaker_map.get(
            turn.speaker_label, (turn.speaker_label, None)
        )
        turn_rows.append(
            {
                "video_id": video_id,
                "voice_id": voice_id,
                "span": ms_range(turn.start_ms, turn.end_ms),
                "speaker_cluster_id": cluster_id,
                "confidence": turn.confidence,
                "chunk_idx": chunk.chunk_idx,
            }
        )
        aligned_turns.append((turn.start_ms, turn.end_ms, cluster_id, voice_id))

    if turn_rows:
        await bulk_upsert(session, SpeakerTurn, turn_rows)

    seg_rows: list[dict[str, Any]] = []
    word_rows: list[dict[str, Any]] = []
    word_counter = 0

    for seg in asr_segments:
        s_ms = int(seg["start_ms"])
        e_ms = max(s_ms, int(seg["end_ms"]))
        mid = (s_ms + e_ms) // 2
        if not (owned_start <= mid < owned_end):
            continue
        seg_id = uuid.uuid4()
        spk_label, voice_id = _best_overlapping_speaker(s_ms, e_ms, aligned_turns)
        seg_idx = chunk.chunk_idx * 10_000 + len(seg_rows)
        seg_rows.append(
            {
                "id": seg_id,
                "video_id": video_id,
                "voice_id": voice_id,
                "span": ms_range(s_ms, e_ms),
                "segment_idx": seg_idx,
                "text": str(seg["text"]),
                "language": seg.get("language"),
                "speaker_label": spk_label,
                "confidence": seg.get("confidence"),
                "chunk_idx": chunk.chunk_idx,
            }
        )
        for w in seg.get("words") or []:
            ws_ms = int(w["start_ms"])
            we_ms = max(ws_ms, int(w["end_ms"]))
            w_spk, _ = _best_overlapping_speaker(ws_ms, we_ms, aligned_turns)
            w_text = str(w["text"]).strip()
            if not w_text:
                continue
            word_rows.append(
                {
                    "video_id": video_id,
                    "segment_id": seg_id,
                    "span": ms_range(ws_ms, we_ms),
                    "word_idx": chunk.chunk_idx * 100_000 + word_counter,
                    "text": w_text,
                    "normalized_text": w_text.lower(),
                    "speaker_label": w_spk or spk_label,
                    "confidence": w.get("confidence"),
                    "chunk_idx": chunk.chunk_idx,
                }
            )
            word_counter += 1

    if seg_rows:
        await bulk_upsert(session, TranscriptSegment, seg_rows)
    if word_rows:
        await bulk_upsert(session, Word, word_rows)

    tag_rows: list[dict[str, Any]] = []
    for tag in events_result.tags:
        mid = (tag.start_ms + tag.end_ms) // 2
        if not (owned_start <= mid < owned_end):
            continue
        tag_rows.append(
            {
                "video_id": video_id,
                "span": ms_range(tag.start_ms, tag.end_ms),
                "label": tag.label,
                "category": tag.category,
                "confidence": tag.confidence,
                "metadata_json": {"window_idx": tag.window_idx},
                "chunk_idx": chunk.chunk_idx,
            }
        )
    if tag_rows:
        await bulk_upsert(session, AudioTag, tag_rows)

    await mark_done(session, chunk.id)
    enqueued_s2 = await maybe_enqueue_stage2(
        session,
        video_id,
        stage_version=chunk.stage_version or "1",
        completing_chunk_ids={chunk.id},
    )
    return Stage1bResult(
        video_id=video_id,
        chunk_idx=chunk.chunk_idx,
        has_audio=True,
        transcript_count=len(seg_rows),
        word_count=len(word_rows),
        speaker_turn_count=len(turn_rows),
        audio_tag_count=len(tag_rows),
        clap_key=clap_key,
        signals_key=signals_key,
        enqueued_stage2=enqueued_s2,
    )


__all__ = [
    "DEFAULT_SPEAKER_SIMILARITY_THRESHOLD",
    "AudioStageModels",
    "Stage1bResult",
    "is_audio_silent",
    "run_stage1b_audio",
    "slice_wav_16k",
]
