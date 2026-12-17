from __future__ import annotations

import asyncio
import io
import logging
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters import (
    EmbeddingGemma2Adapter,
    FusedInput,
    MultimodalEmbedder,
    OCRAdapter,
    PersonFaceTracker,
    PyAnnoteDiarizerAdapter,
    RapidOCRAdapter,
    SpeakerDiarizer,
    TrackedObservation,
    VLMClientProtocol,
    VLMEventAnalysis,
    VLLMGemmaClient,
    YoloInsightFaceTracker,
    cluster_track_embeddings,
    extract_unique_ocr,
    link_speakers_to_entities,
    match_speaker_for_span,
    slice_wav_to_float32,
)
from apps.worker.stages.s1_core_index import sample_chunk_frames
from packages.core.config import ModelManifest, Settings
from packages.core.db import (
    Chunk,
    Entity,
    EntityTrack,
    Event,
    MediaAsset,
    ModelRun,
    SpeakerTurn,
    StageRun,
    TranscriptSegment,
    Video,
    enqueue_stage_run,
)
from packages.core.storage import ObjectStore
from packages.core.vector import EventVectorPoint, QdrantVectorIndex, deterministic_point_id

logger = logging.getLogger(__name__)


def _webp_to_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


async def run_s2_enrich(
    session: AsyncSession,
    object_store: ObjectStore,
    settings: Settings,
    run: StageRun,
    *,
    vlm_client: VLMClientProtocol | None = None,
    embedder: MultimodalEmbedder | None = None,
    tracker: PersonFaceTracker | None = None,
    diarizer: SpeakerDiarizer | None = None,
    ocr: OCRAdapter | None = None,
    vector_index: QdrantVectorIndex | None = None,
) -> dict[str, Any]:
    """Enrich chunk events via Gemma 4 VLM, OCR, continuous entity tracking, and diarization."""
    t0 = time.perf_counter()
    if run.chunk_id is None:
        raise ValueError("s2_enrich requires chunk_id")

    video = await session.scalar(select(Video).where(Video.id == run.video_id))
    chunk = await session.scalar(select(Chunk).where(Chunk.id == run.chunk_id))
    if video is None or chunk is None:
        raise ValueError(f"Missing video ({run.video_id}) or chunk ({run.chunk_id})")

    events = list(
        (
            await session.scalars(
                select(Event).where(Event.chunk_id == chunk.id).order_by(Event.start_ms.asc())
            )
        ).all()
    )
    transcripts = list(
        (
            await session.scalars(
                select(TranscriptSegment)
                .where(
                    TranscriptSegment.video_id == video.id,
                    TranscriptSegment.start_ms >= chunk.start_ms,
                    TranscriptSegment.start_ms < chunk.end_ms,
                )
                .order_by(TranscriptSegment.start_ms.asc())
            )
        ).all()
    )

    profile = settings.load_profile()
    vlm_cfg = profile.get("vlm", {})
    perc_cfg = profile.get("perception", {})
    asr_cfg = profile.get("asr", {})

    dedupe_thresh = float(vlm_cfg.get("dedupe_cosine_threshold", 0.96))
    vlm_batch_size = max(1, int(vlm_cfg.get("batch_size", 16)))
    tracking_fps = float(perc_cfg.get("tracking_fps", 2.0))
    enable_tracking = settings.enable_entity_tracking and bool(
        perc_cfg.get("enable_entity_tracking", True)
    )
    enable_diarization = settings.enable_diarization and bool(
        perc_cfg.get("enable_diarization", True)
    )
    enable_ocr = settings.enable_ocr and bool(perc_cfg.get("enable_ocr", True))
    refine_subtitles = bool(asr_cfg.get("enable_contextual_subtitle_refine", False))

    active_vlm = vlm_client or VLLMGemmaClient(
        base_url=settings.vllm_base_url,
        model=settings.vllm_model,
        api_key=settings.vllm_api_key,
    )
    active_embedder = embedder or EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    active_ocr = ocr or RapidOCRAdapter()
    active_tracker = tracker or YoloInsightFaceTracker()
    active_diarizer = diarizer or PyAnnoteDiarizerAdapter()
    active_qdrant = vector_index or QdrantVectorIndex(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        dim=settings.embedding_dim,
    )
    owns_qdrant = vector_index is None

    try:
        # 1. Load keyframes & run selective OCR
        keyframes: list[Image.Image | None] = []
        ocr_texts: list[str] = []
        for ev in events:
            kf_key = f"videos/{video.id}/keyframes/{ev.id}.webp"
            img: Image.Image | None = None
            if await object_store.exists(kf_key):
                img = _webp_to_image(await object_store.get_bytes(kf_key))
            keyframes.append(img)
            if enable_ocr and img is not None:
                txt, clocks = await extract_unique_ocr(active_ocr, [img])
                ocr_texts.append(txt)
                if clocks:
                    ev.metadata_json = {**ev.metadata_json, "clock_readings": clocks}
            else:
                ocr_texts.append(ev.ocr_text or "")

        # 2. Neighbor-frame deduplication before batched VLM calls
        img_indices = [i for i, im in enumerate(keyframes) if im is not None]
        kf_vecs = (
            await active_embedder.embed_images([keyframes[i] for i in img_indices if keyframes[i] is not None])
            if img_indices
            else np.zeros((0, settings.embedding_dim), dtype=np.float32)
        )
        kf_vec_map = {idx: kf_vecs[k] for k, idx in enumerate(img_indices)}

        analyses: dict[int, VLMEventAnalysis] = {}
        sem = asyncio.Semaphore(vlm_batch_size)
        tasks: list[tuple[int, asyncio.Task[VLMEventAnalysis]]] = []

        async def _call_vlm(idx: int, frames_in: list[Image.Image], tr_txt: str, o_txt: str) -> VLMEventAnalysis:
            async with sem:
                try:
                    return await active_vlm.analyze_event(
                        frames=frames_in, transcript=tr_txt, ocr_text=o_txt
                    )
                except Exception as exc:
                    logger.warning("VLM analyze failed for event %s: %s", events[idx].id, exc)
                    return VLMEventAnalysis(uncertainty="vlm_unavailable")

        prev_unique_idx: int | None = None
        deduped_from: dict[int, int] = {}
        for i, ev in enumerate(events):
            im = keyframes[i]
            if (
                prev_unique_idx is not None
                and i in kf_vec_map
                and prev_unique_idx in kf_vec_map
                and float(np.dot(kf_vec_map[i], kf_vec_map[prev_unique_idx])) >= dedupe_thresh
            ):
                deduped_from[i] = prev_unique_idx
                continue
            prev_unique_idx = i
            frames_in = [im] if im is not None else []
            tasks.append((i, asyncio.create_task(_call_vlm(i, frames_in, ev.transcript_text, ocr_texts[i]))))

        for idx, t in tasks:
            analyses[idx] = await t
        for dup_idx, src_idx in deduped_from.items():
            analyses[dup_idx] = analyses[src_idx]

        # 3. Continuous entity tracking & voice diarization
        proxy_asset = await session.scalar(
            select(MediaAsset).where(MediaAsset.video_id == video.id, MediaAsset.asset_type == "proxy")
        )
        audio_asset = await session.scalar(
            select(MediaAsset).where(MediaAsset.video_id == video.id, MediaAsset.asset_type == "audio_16k")
        )

        observations: list[TrackedObservation] = []
        track_to_entity: dict[str, uuid.UUID] = {}
        diarized_spans = []

        with tempfile.TemporaryDirectory(prefix=f"ami_s2_{chunk.id}_") as tmp:
            tmp_dir = Path(tmp)
            if enable_tracking and video.has_video and proxy_asset is not None:
                local_vid = tmp_dir / "proxy.mp4"
                await object_store.get_file(proxy_asset.object_key, local_vid)
                t_frames, t_pts = sample_chunk_frames(
                    local_vid,
                    start_ms=chunk.start_ms,
                    end_ms=chunk.end_ms,
                    sample_fps=tracking_fps,
                )
                observations = await active_tracker.track_frames(t_frames, t_pts)

                await session.execute(
                    delete(EntityTrack).where(
                        EntityTrack.video_id == video.id,
                        EntityTrack.frame_ms >= chunk.start_ms,
                        EntityTrack.frame_ms < chunk.end_ms,
                    )
                )

                # Group embeddings per track and cluster recurring people
                track_embs: dict[str, list[float]] = {}
                for obs in observations:
                    if obs.face_embedding and obs.track_id not in track_embs:
                        track_embs[obs.track_id] = obs.face_embedding
                cluster_map = cluster_track_embeddings(track_embs)
                cluster_entities: dict[int, Entity] = {}
                for trk_id in sorted({o.track_id for o in observations}):
                    cid = cluster_map.get(trk_id)
                    if cid is not None and cid in cluster_entities:
                        track_to_entity[trk_id] = cluster_entities[cid].id
                        continue
                    ent = Entity(
                        name=f"Person {trk_id}",
                        entity_type="person",
                        color="#ef4444",
                        is_named=False,
                        metadata_json={"video_id": str(video.id), "track_id": trk_id},
                    )
                    session.add(ent)
                    await session.flush()
                    if cid is not None:
                        cluster_entities[cid] = ent
                    track_to_entity[trk_id] = ent.id

                for obs in observations:
                    session.add(
                        EntityTrack(
                            video_id=video.id,
                            entity_id=track_to_entity.get(obs.track_id),
                            track_id=obs.track_id,
                            label=obs.label,
                            frame_ms=obs.frame_ms,
                            x1=obs.box.x1,
                            y1=obs.box.y1,
                            x2=obs.box.x2,
                            y2=obs.box.y2,
                            confidence=obs.confidence,
                        )
                    )

            local_audio: Path | None = None
            if enable_diarization and video.has_audio and audio_asset is not None:
                local_audio = tmp_dir / "audio_16k.wav"
                await object_store.get_file(audio_asset.object_key, local_audio)
                diarized_spans = await active_diarizer.diarize_chunk(
                    local_audio,
                    offset_ms=chunk.start_ms,
                    start_s=chunk.start_ms / 1000.0,
                    duration_s=(chunk.end_ms - chunk.start_ms) / 1000.0,
                )
                await session.execute(
                    delete(SpeakerTurn).where(
                        SpeakerTurn.video_id == video.id,
                        SpeakerTurn.start_ms >= chunk.start_ms,
                        SpeakerTurn.start_ms < chunk.end_ms,
                    )
                )
                speaker_entities = link_speakers_to_entities(
                    diarized_spans, observations, track_to_entity
                )
                for sp in diarized_spans:
                    session.add(
                        SpeakerTurn(
                            video_id=video.id,
                            speaker_id=sp.speaker_id,
                            entity_id=speaker_entities.get(sp.speaker_id),
                            start_ms=sp.start_ms,
                            end_ms=sp.end_ms,
                            confidence=sp.confidence,
                        )
                    )
                for tr in transcripts:
                    matched_spk = match_speaker_for_span(tr.start_ms, tr.end_ms, diarized_spans)
                    if matched_spk:
                        tr.speaker_id = matched_spk

            # 4. Update Events, optional subtitle refinement, and refresh 768-d Qdrant views
            combined_texts: list[str] = []
            audios_for_fusion: list[np.ndarray | None] = []
            for i, ev in enumerate(events):
                ana = analyses.get(i) or VLMEventAnalysis()
                ev.caption = ana.caption
                ev.ocr_text = ocr_texts[i]
                ev.metadata_json = {
                    **ev.metadata_json,
                    "actions": ana.actions,
                    "objects": ana.objects,
                    "entities": ana.entities,
                    "shot_type": ana.shot_type,
                    "cinematography": ana.cinematography,
                    "moderation_flags": ana.moderation_flags,
                    "uncertainty": ana.uncertainty,
                }
                full_text = " ".join(p for p in (ev.caption, ev.ocr_text, ev.transcript_text) if p).strip()
                ev.search_tsv = func.to_tsvector("simple", full_text) if full_text else None
                combined_texts.append(full_text)

                aud_arr: np.ndarray | None = None
                if local_audio is not None:
                    arr = slice_wav_to_float32(
                        local_audio,
                        start_s=ev.start_ms / 1000.0,
                        duration_s=(ev.end_ms - ev.start_ms) / 1000.0,
                    )
                    if len(arr) >= 1600 and float(np.max(np.abs(arr))) > 1e-4:
                        aud_arr = arr
                audios_for_fusion.append(aud_arr)

            if refine_subtitles and transcripts:
                for tr in transcripts:
                    vis_ctx = next(
                        (
                            ev.caption
                            for ev in events
                            if min(ev.end_ms, tr.end_ms) > max(ev.start_ms, tr.start_ms) and ev.caption
                        ),
                        "",
                    )
                    try:
                        tr.text = await active_vlm.refine_transcript(
                            raw_text=tr.text,
                            visual_context=vis_ctx,
                            language=tr.language,
                        )
                    except Exception:
                        pass

            await session.flush()

            manifest_hash = run.manifest_hash or ModelManifest.from_settings(settings).manifest_hash()
            if events:
                non_empty_idx = [i for i, t in enumerate(combined_texts) if t]
                text_vecs = (
                    await active_embedder.embed_texts([combined_texts[i] for i in non_empty_idx])
                    if non_empty_idx
                    else np.zeros((0, settings.embedding_dim), dtype=np.float32)
                )
                text_map = {idx: text_vecs[k].tolist() for k, idx in enumerate(non_empty_idx)}

                fused_vecs = await active_embedder.embed_fused(
                    [
                        FusedInput(text=combined_texts[i], image=keyframes[i], audio=audios_for_fusion[i])
                        for i in range(len(events))
                    ]
                )

                points: list[EventVectorPoint] = []
                for i, ev in enumerate(events):
                    vecs: dict[str, list[float]] = {"fused": fused_vecs[i].tolist()}
                    if i in text_map:
                        vecs["text"] = text_map[i]
                    if i in kf_vec_map:
                        vecs["visual"] = kf_vec_map[i].tolist()
                    points.append(
                        EventVectorPoint(
                            point_id=deterministic_point_id(video.id, "event", ev.id),
                            video_id=str(video.id),
                            event_id=str(ev.id),
                            level="event",
                            start_ms=ev.start_ms,
                            end_ms=ev.end_ms,
                            best_frame_ms=ev.best_frame_ms,
                            domain=video.domain,
                            language=video.language or "en",
                            manifest_hash=manifest_hash,
                            vectors=vecs,
                        )
                    )
                await active_qdrant.ensure_collection()
                await active_qdrant.upsert_points(points)

        chunk.status = "enriched"
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        session.add(
            ModelRun(
                video_id=video.id,
                stage="s2_enrich",
                manifest_hash=manifest_hash,
                model_name=settings.vllm_model,
                duration_ms=elapsed_ms,
                items_processed=len(events),
            )
        )
        await enqueue_stage_run(
            session,
            video_id=video.id,
            chunk_id=None,
            stage="s3_hierarchy",
            priority=150,
            manifest_hash=manifest_hash,
        )
        return {
            "events_enriched": len(events),
            "vlm_calls": len(tasks),
            "vlm_deduped": len(deduped_from),
            "track_observations": len(observations),
            "speaker_turns": len(diarized_spans),
            "duration_ms": elapsed_ms,
        }
    finally:
        if owns_qdrant:
            await active_qdrant.close()
