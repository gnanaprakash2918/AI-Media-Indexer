from __future__ import annotations

import io
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import av
import numpy as np
from PIL import Image
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters import (
    ASREngine,
    EmbeddingGemma2Adapter,
    FasterWhisperASRAdapter,
    FusedInput,
    MultimodalEmbedder,
    TranscriptSegmentResult,
    detect_shot_cuts,
    segment_events,
    slice_wav_to_float32,
)
from packages.core.config import ModelManifest, Settings
from packages.core.db import (
    Chunk,
    Event,
    MediaAsset,
    ModelRun,
    StageRun,
    TranscriptSegment,
    Video,
    enqueue_stage_run,
)
from packages.core.storage import ObjectStore
from packages.core.vector import EventVectorPoint, QdrantVectorIndex, deterministic_point_id


def sample_chunk_frames(
    video_path: Path,
    *,
    start_ms: int,
    end_ms: int,
    sample_fps: float = 1.0,
) -> tuple[list[Image.Image], list[int]]:
    """Decode frames at sample_fps inside [start_ms, end_ms) using VFR-safe PTS."""
    step_ms = max(100, int(round(1000.0 / max(0.1, sample_fps))))
    frames: list[Image.Image] = []
    pts_list: list[int] = []
    next_target = start_ms

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return frames, pts_list
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        if start_ms > 0:
            seek_pts = int((start_ms / 1000.0) / tb)
            container.seek(max(0, seek_pts), stream=stream, any_frame=False, backward=True)

        origin_ms: int | None = None
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            ts_ms = int(round(frame.pts * tb * 1000))
            if origin_ms is None and start_ms == 0:
                origin_ms = ts_ms
            if origin_ms is not None:
                ts_ms -= origin_ms
            if ts_ms < start_ms:
                continue
            if ts_ms >= end_ms:
                break
            if ts_ms >= next_target:
                frames.append(frame.to_image().convert("RGB"))
                pts_list.append(ts_ms)
                next_target = ts_ms + step_ms

    return frames, pts_list


def _image_to_webp(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=82)
    return buf.getvalue()


def _nearest_frame(
    target_ms: int,
    frames: list[Image.Image],
    pts_list: list[int],
) -> Image.Image | None:
    if not frames or not pts_list:
        return None
    idx = min(range(len(pts_list)), key=lambda i: abs(pts_list[i] - target_ms))
    return frames[idx]


async def run_s1_core_index(
    session: AsyncSession,
    object_store: ObjectStore,
    settings: Settings,
    run: StageRun,
    *,
    embedder: MultimodalEmbedder | None = None,
    asr_engine: ASREngine | None = None,
    vector_index: QdrantVectorIndex | None = None,
) -> dict[str, Any]:
    """Chunk-level progressive indexing: ASR + shots + events + EmbeddingGemma 2 + Qdrant."""
    t0 = time.perf_counter()
    if run.chunk_id is None:
        raise ValueError("s1_core_index requires chunk_id")

    video = await session.scalar(select(Video).where(Video.id == run.video_id))
    chunk = await session.scalar(select(Chunk).where(Chunk.id == run.chunk_id))
    if video is None or chunk is None:
        raise ValueError(f"Missing video ({run.video_id}) or chunk ({run.chunk_id})")

    profile = settings.load_profile()
    sample_fps = float(profile.get("perception", {}).get("sample_fps", 1.0))

    proxy_asset = await session.scalar(
        select(MediaAsset).where(MediaAsset.video_id == video.id, MediaAsset.asset_type == "proxy")
    )
    if proxy_asset is None and video.has_video:
        proxy_asset = await session.scalar(
            select(MediaAsset).where(MediaAsset.video_id == video.id, MediaAsset.asset_type == "original")
        )
    audio_asset = await session.scalar(
        select(MediaAsset).where(MediaAsset.video_id == video.id, MediaAsset.asset_type == "audio_16k")
    )

    active_embedder = embedder or EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    active_asr = asr_engine or FasterWhisperASRAdapter(
        model_size=settings.asr_model,
        enable_indic_router=settings.enable_tamil_indic_router,
    )
    active_qdrant = vector_index or QdrantVectorIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    owns_qdrant = vector_index is None

    try:
        with tempfile.TemporaryDirectory(prefix=f"ami_s1_{chunk.id}_") as tmp:
            tmp_dir = Path(tmp)
            frames: list[Image.Image] = []
            frame_pts_ms: list[int] = []
            if video.has_video and proxy_asset is not None:
                local_video = tmp_dir / "proxy.mp4"
                await object_store.get_file(proxy_asset.object_key, local_video)
                frames, frame_pts_ms = sample_chunk_frames(
                    local_video,
                    start_ms=chunk.overlap_start_ms,
                    end_ms=chunk.overlap_end_ms,
                    sample_fps=sample_fps,
                )

            transcripts: list[TranscriptSegmentResult] = []
            local_audio: Path | None = None
            if video.has_audio and audio_asset is not None:
                local_audio = tmp_dir / "audio_16k.wav"
                await object_store.get_file(audio_asset.object_key, local_audio)
                transcripts = await active_asr.transcribe_chunk(
                    local_audio,
                    offset_ms=chunk.start_ms,
                    start_s=chunk.start_ms / 1000.0,
                    duration_s=(chunk.end_ms - chunk.start_ms) / 1000.0,
                )

            # Canonical idempotency: clear prior outputs inside this chunk before inserting
            await session.execute(delete(Event).where(Event.chunk_id == chunk.id))
            await session.execute(
                delete(TranscriptSegment).where(
                    TranscriptSegment.video_id == video.id,
                    TranscriptSegment.start_ms >= chunk.start_ms,
                    TranscriptSegment.start_ms < chunk.end_ms,
                )
            )

            speech_spans = [(t.start_ms, t.end_ms) for t in transcripts]
            for tr in transcripts:
                session.add(
                    TranscriptSegment(
                        video_id=video.id,
                        start_ms=tr.start_ms,
                        end_ms=tr.end_ms,
                        language=tr.language,
                        text=tr.text,
                        words_json=[
                            {
                                "start_ms": w.start_ms,
                                "end_ms": w.end_ms,
                                "word": w.word,
                                "probability": w.probability,
                            }
                            for w in tr.words
                        ],
                        confidence=tr.confidence,
                    )
                )

            shot_cuts = detect_shot_cuts(frames, frame_pts_ms) if frames else []
            event_spans = segment_events(
                chunk_start_ms=chunk.start_ms,
                chunk_end_ms=chunk.end_ms,
                shot_cuts_ms=shot_cuts,
                speech_spans_ms=speech_spans,
                frames=frames,
                frame_pts_ms=frame_pts_ms,
            )

            manifest_hash = run.manifest_hash or ModelManifest.from_settings(settings).manifest_hash()
            event_rows: list[Event] = []
            event_texts: list[str] = []
            event_images: list[Image.Image | None] = []
            event_audios: list[np.ndarray | None] = []

            for span in event_spans:
                ev_id = uuid.uuid4()
                local_tr = " ".join(
                    tr.text
                    for tr in transcripts
                    if min(tr.end_ms, span.end_ms) > max(tr.start_ms, span.start_ms)
                ).strip()
                kf = _nearest_frame(span.best_frame_ms, frames, frame_pts_ms)
                if kf is not None:
                    kf_key = f"videos/{video.id}/keyframes/{ev_id}.webp"
                    await object_store.put_bytes(kf_key, _image_to_webp(kf))

                audio_slice: np.ndarray | None = None
                if local_audio is not None:
                    arr = slice_wav_to_float32(
                        local_audio,
                        start_s=span.start_ms / 1000.0,
                        duration_s=(span.end_ms - span.start_ms) / 1000.0,
                    )
                    if len(arr) >= 1600 and float(np.max(np.abs(arr))) > 1e-4:
                        audio_slice = arr

                row = Event(
                    id=ev_id,
                    video_id=video.id,
                    chunk_id=chunk.id,
                    start_ms=span.start_ms,
                    end_ms=span.end_ms,
                    best_frame_ms=span.best_frame_ms,
                    transcript_text=local_tr,
                    metadata_json={"source": span.source},
                    search_tsv=func.to_tsvector("simple", local_tr) if local_tr else None,
                    manifest_hash=manifest_hash,
                )
                session.add(row)
                event_rows.append(row)
                event_texts.append(local_tr)
                event_images.append(kf)
                event_audios.append(audio_slice)

            await session.flush()

            # Batch compute full 768-d EmbeddingGemma 2 views
            text_indices = [i for i, t in enumerate(event_texts) if t]
            img_indices = [i for i, im in enumerate(event_images) if im is not None]
            aud_indices = [i for i, a in enumerate(event_audios) if a is not None]

            text_vecs = (
                await active_embedder.embed_texts([event_texts[i] for i in text_indices])
                if text_indices
                else np.zeros((0, settings.embedding_dim), dtype=np.float32)
            )
            img_vecs = (
                await active_embedder.embed_images([event_images[i] for i in img_indices if event_images[i] is not None])
                if img_indices
                else np.zeros((0, settings.embedding_dim), dtype=np.float32)
            )
            aud_vecs = (
                await active_embedder.embed_audio([event_audios[i] for i in aud_indices if event_audios[i] is not None])
                if aud_indices
                else np.zeros((0, settings.embedding_dim), dtype=np.float32)
            )

            fused_inputs = [
                FusedInput(text=event_texts[i], image=event_images[i], audio=event_audios[i])
                for i in range(len(event_rows))
            ]
            fused_vecs = await active_embedder.embed_fused(fused_inputs)

            text_map = {idx: text_vecs[k].tolist() for k, idx in enumerate(text_indices)}
            img_map = {idx: img_vecs[k].tolist() for k, idx in enumerate(img_indices)}
            aud_map = {idx: aud_vecs[k].tolist() for k, idx in enumerate(aud_indices)}

            points: list[EventVectorPoint] = []
            lang = transcripts[0].language if transcripts else (video.language or "unknown")
            for i, row in enumerate(event_rows):
                vecs: dict[str, list[float]] = {"fused": fused_vecs[i].tolist()}
                if i in text_map:
                    vecs["text"] = text_map[i]
                if i in img_map:
                    vecs["visual"] = img_map[i]
                if i in aud_map:
                    vecs["audio"] = aud_map[i]
                points.append(
                    EventVectorPoint(
                        point_id=deterministic_point_id(video.id, "event", row.id),
                        video_id=str(video.id),
                        event_id=str(row.id),
                        level="event",
                        start_ms=row.start_ms,
                        end_ms=row.end_ms,
                        best_frame_ms=row.best_frame_ms,
                        domain=video.domain,
                        language=lang,
                        manifest_hash=manifest_hash,
                        vectors=vecs,
                    )
                )

            await active_qdrant.ensure_collection()
            upserted = await active_qdrant.upsert_points(points)

            chunk.status = "indexed"
            await session.execute(
                update(Video)
                .where(Video.id == video.id, Video.status.in_(["uploaded", "proxy_ready"]))
                .values(status="searchable", language=lang)
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            session.add(
                ModelRun(
                    video_id=video.id,
                    stage="s1_core_index",
                    manifest_hash=manifest_hash,
                    model_name=settings.embedding_model,
                    duration_ms=elapsed_ms,
                    items_processed=len(event_rows),
                )
            )
            await enqueue_stage_run(
                session,
                video_id=video.id,
                chunk_id=chunk.id,
                stage="s2_enrich",
                priority=120,
                manifest_hash=manifest_hash,
            )
            return {
                "events": len(event_rows),
                "transcript_segments": len(transcripts),
                "qdrant_points": upserted,
                "duration_ms": elapsed_ms,
            }
    finally:
        if owns_qdrant:
            await active_qdrant.close()
