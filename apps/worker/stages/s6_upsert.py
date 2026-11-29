from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.bge_m3 import BGEM3Adapter, SparseVectorData
from apps.worker.stages._common import (
    load_npy_bytes,
    load_stitched_audio_clap,
    load_stitched_visual_signals,
    mean_unit_vector,
    segment_frame_indices,
    spans_overlap,
)
from apps.worker.stages.s0_proxy import CHUNK_OVERLAP_MS, StageObjectStore
from packages.core.config import (
    ModelManifest,
    Settings,
    manifest_from_settings,
    verify_or_lock_library_manifests,
)
from packages.core.db.models import (
    Appearance,
    AudioTag,
    CanonicalEntity,
    Chapter,
    ChunkState,
    EmotionSpan,
    EntityEventCaption,
    Event,
    FaceTrack,
    ModelRun,
    ObjectTrack,
    Scene,
    Video,
    Voice,
)
from packages.core.vector.qdrant_index import (
    DEFAULT_UPSERT_BATCH_SIZE,
    QdrantVectorIndex,
    deterministic_point_id,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Stage6Result:
    """Summary counts from Stage 6 batched Qdrant upsert."""

    video_id: UUID
    segments_upserted: int
    entities_global_upserted: int
    entities_events_upserted: int
    faces_upserted: int
    voices_upserted: int
    objects_upserted: int
    reid_upserted: int
    duration_ms: int


def _normalize_unit_matrix(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr.astype(np.float32)
    f32 = arr.astype(np.float32)
    norms = np.maximum(np.linalg.norm(f32, axis=1, keepdims=True), 1e-12)
    return (f32 / norms).astype(np.float32)


def _mean_siglip_for_span(
    ts_arr: np.ndarray,
    unit_vecs: np.ndarray,
    start_ms: int,
    end_ms: int,
) -> list[float] | None:
    if ts_arr.size == 0 or unit_vecs.shape[0] == 0:
        return None
    idx = segment_frame_indices(ts_arr, start_ms, end_ms)
    if idx.size == 0:
        return None
    vec = mean_unit_vector(unit_vecs, idx)
    if float(np.linalg.norm(vec)) <= 1e-12:
        return None
    return [float(x) for x in vec.tolist()]


def _mean_clap_for_span(
    window_spans: Sequence[tuple[int, int]],
    unit_vecs: np.ndarray,
    start_ms: int,
    end_ms: int,
) -> list[float] | None:
    if not window_spans or unit_vecs.shape[0] == 0:
        return None
    indices = np.asarray(
        [
            i
            for i, (ws, we) in enumerate(window_spans)
            if spans_overlap(start_ms, end_ms, ws, we)
        ],
        dtype=np.int64,
    )
    if indices.size == 0:
        return None
    vec = mean_unit_vector(unit_vecs, indices)
    if float(np.linalg.norm(vec)) <= 1e-12:
        return None
    return [float(x) for x in vec.tolist()]


def _sparse_to_payload(sparse: SparseVectorData) -> dict[str, Any]:
    return {"indices": list(sparse.indices), "values": list(sparse.values)}


async def _load_vector_from_ref(
    object_store: StageObjectStore,
    ref: str | None,
    expected_dim: int,
) -> list[float] | None:
    if not ref:
        return None
    try:
        raw = await object_store.get_object(ref)
    except FileNotFoundError:
        return None
    arr = load_npy_bytes(raw).astype(np.float32).reshape(-1)
    if arr.size != expected_dim:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return [float(x) for x in (arr / norm).tolist()]


async def run_stage6_upsert(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    *,
    qdrant_index: QdrantVectorIndex | None = None,
    bge_adapter: BGEM3Adapter | None = None,
    settings: Settings | None = None,
    manifest: ModelManifest | None = None,
    overlap_ms: int = CHUNK_OVERLAP_MS,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
) -> Stage6Result:
    """Batch-upsert multi-vector embeddings and filter-only payloads for `video_id` into Qdrant."""
    t_start = time.perf_counter()
    cfg = settings or Settings()
    active_manifest = manifest or manifest_from_settings(cfg)

    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    await verify_or_lock_library_manifests(session, active_manifest, lock_empty=True)

    owned_qdrant = qdrant_index is None
    q_index = qdrant_index or QdrantVectorIndex(
        url=cfg.qdrant_url,
        manifest=active_manifest,
    )
    owned_bge = bge_adapter is None
    text_encoder = bge_adapter or BGEM3Adapter(model_name=active_manifest.text_model)

    try:
        await q_index.verify_manifest_lock(active_manifest)
        await q_index.ensure_all_collections()

        lib_id_str = str(video.library_id)
        vid_id_str = str(video.id)

        # Load stitched SigLIP (1152-d) and CLAP (512-d) chunk signals
        s1a_chunks = list(
            (
                await session.scalars(
                    select(ChunkState).where(
                        ChunkState.video_id == video_id,
                        ChunkState.stage == "s1a_visual",
                        ChunkState.status == "done",
                    )
                )
            ).all()
        )
        if s1a_chunks:
            ts_list, raw_vis, _, _ = await load_stitched_visual_signals(
                object_store, video_id, s1a_chunks, video.duration_ms, overlap_ms
            )
            ts_arr = np.asarray(ts_list, dtype=np.int64)
            vis_unit = _normalize_unit_matrix(raw_vis)
        else:
            ts_arr = np.empty((0,), dtype=np.int64)
            vis_unit = np.empty((0, active_manifest.vision_dim), dtype=np.float32)

        s1b_chunks = list(
            (
                await session.scalars(
                    select(ChunkState).where(
                        ChunkState.video_id == video_id,
                        ChunkState.stage == "s1b_audio",
                        ChunkState.status == "done",
                    )
                )
            ).all()
        )
        if s1b_chunks:
            clap_spans, raw_clap = await load_stitched_audio_clap(
                object_store, video_id, s1b_chunks, video.duration_ms, overlap_ms
            )
            clap_unit = _normalize_unit_matrix(raw_clap)
        else:
            clap_spans = []
            clap_unit = np.empty((0, active_manifest.audio_dim), dtype=np.float32)

        # Query timeline entities & tags for filter-only payloads
        events = list(
            (
                await session.scalars(
                    select(Event)
                    .where(Event.video_id == video_id, Event.is_idle.is_(False))
                    .order_by(Event.event_idx.asc(), func.lower(Event.span).asc())
                )
            ).all()
        )
        scenes = list(
            (
                await session.scalars(
                    select(Scene)
                    .where(Scene.video_id == video_id)
                    .order_by(func.lower(Scene.span).asc())
                )
            ).all()
        )
        chapters = list(
            (
                await session.scalars(
                    select(Chapter)
                    .where(Chapter.video_id == video_id)
                    .order_by(Chapter.chapter_idx.asc(), func.lower(Chapter.span).asc())
                )
            ).all()
        )
        audio_tags = list(
            (
                await session.scalars(
                    select(AudioTag).where(AudioTag.video_id == video_id)
                )
            ).all()
        )
        emotions = list(
            (
                await session.scalars(
                    select(EmotionSpan).where(EmotionSpan.video_id == video_id)
                )
            ).all()
        )
        appearances = list(
            (
                await session.scalars(
                    select(Appearance).where(Appearance.video_id == video_id)
                )
            ).all()
        )
        entity_event_rows = list(
            (
                await session.execute(
                    select(EntityEventCaption, Event.span)
                    .join(Event, EntityEventCaption.event_id == Event.id)
                    .where(Event.video_id == video_id)
                )
            ).all()
        )
        canonical_entities = list(
            (
                await session.scalars(
                    select(CanonicalEntity).where(
                        CanonicalEntity.library_id == video.library_id,
                        (CanonicalEntity.video_id == video_id)
                        | (CanonicalEntity.video_id.is_(None)),
                    )
                )
            ).all()
        )

        # Index entity_ids by event_id and span
        entities_by_event: dict[UUID, set[str]] = {}
        for app in appearances:
            if app.event_id is not None:
                entities_by_event.setdefault(app.event_id, set()).add(str(app.entity_id))
        for eec, _ in entity_event_rows:
            entities_by_event.setdefault(eec.event_id, set()).add(str(eec.entity_id))

        tag_spans = [
            (int(t.span.lower or 0), int(t.span.upper or 0), t.label)
            for t in audio_tags
            if t.label
        ] + [
            (int(em.span.lower or 0), int(em.span.upper or 0), em.emotion)
            for em in emotions
            if em.emotion
        ]

        # Collect texts for single batched BGE-M3 encoding pass
        text_items: list[str] = []

        segment_specs: list[tuple[str, int, dict[str, Any], dict[str, Any]]] = []

        for ev in events:
            s_ms = int(ev.span.lower or 0)
            e_ms = int(ev.span.upper or 0)
            ev_text = (ev.combined_text or "").strip()
            if not ev_text and isinstance(ev.caption_json, dict):
                ev_text = str(ev.caption_json.get("visual_caption") or "").strip()

            text_idx = -1
            if ev_text:
                text_idx = len(text_items)
                text_items.append(ev_text)

            vec_map: dict[str, Any] = {}
            sig_vec = _mean_siglip_for_span(ts_arr, vis_unit, s_ms, e_ms)
            if sig_vec is not None:
                vec_map["siglip"] = sig_vec
            clap_vec = _mean_clap_for_span(clap_spans, clap_unit, s_ms, e_ms)
            if clap_vec is not None:
                vec_map["clap"] = clap_vec

            ev_tags = sorted(
                {
                    lbl
                    for ts, te, lbl in tag_spans
                    if spans_overlap(s_ms, e_ms, ts, te)
                }
            )
            ev_entities = sorted(entities_by_event.get(ev.id, set()))
            segment_specs.append(
                (
                    deterministic_point_id("event", ev.id),
                    text_idx,
                    vec_map,
                    {
                        "library_id": lib_id_str,
                        "video_id": vid_id_str,
                        "level": "event",
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "entity_ids": ev_entities,
                        "tags": ev_tags,
                    },
                )
            )

        for scene in scenes:
            s_ms = int(scene.span.lower or 0)
            e_ms = int(scene.span.upper or 0)
            sc_text = f"{scene.title or ''} {scene.summary or ''}".strip()
            text_idx = -1
            if sc_text:
                text_idx = len(text_items)
                text_items.append(sc_text)

            vec_map = {}
            sig_vec = _mean_siglip_for_span(ts_arr, vis_unit, s_ms, e_ms)
            if sig_vec is not None:
                vec_map["siglip"] = sig_vec
            clap_vec = _mean_clap_for_span(clap_spans, clap_unit, s_ms, e_ms)
            if clap_vec is not None:
                vec_map["clap"] = clap_vec

            segment_specs.append(
                (
                    deterministic_point_id("scene", scene.id),
                    text_idx,
                    vec_map,
                    {
                        "library_id": lib_id_str,
                        "video_id": vid_id_str,
                        "level": "scene",
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "entity_ids": [],
                        "tags": [],
                    },
                )
            )

        for chap in chapters:
            s_ms = int(chap.span.lower or 0)
            e_ms = int(chap.span.upper or 0)
            ch_text = f"{chap.title or ''} {chap.summary or ''}".strip()
            text_idx = -1
            if ch_text:
                text_idx = len(text_items)
                text_items.append(ch_text)

            vec_map = {}
            sig_vec = _mean_siglip_for_span(ts_arr, vis_unit, s_ms, e_ms)
            if sig_vec is not None:
                vec_map["siglip"] = sig_vec
            clap_vec = _mean_clap_for_span(clap_spans, clap_unit, s_ms, e_ms)
            if clap_vec is not None:
                vec_map["clap"] = clap_vec

            segment_specs.append(
                (
                    deterministic_point_id("chapter", chap.id),
                    text_idx,
                    vec_map,
                    {
                        "library_id": lib_id_str,
                        "video_id": vid_id_str,
                        "level": "chapter",
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "entity_ids": [],
                        "tags": [],
                    },
                )
            )

        ent_global_specs: list[tuple[str, int, dict[str, Any]]] = []
        for ent in canonical_entities:
            aliases_str = " ".join(ent.aliases or [])
            ent_text = f"{ent.name} {aliases_str} {ent.summary or ''}".strip()
            if not ent_text:
                continue
            t_idx = len(text_items)
            text_items.append(ent_text)
            payload: dict[str, Any] = {
                "library_id": lib_id_str,
                "level": "entity_global",
                "entity_ids": [str(ent.entity_id)],
                "tags": [ent.entity_type] if ent.entity_type else [],
            }
            if ent.video_id is not None:
                payload["video_id"] = str(ent.video_id)
            ent_global_specs.append(
                (deterministic_point_id("canonical_entity", ent.entity_id), t_idx, payload)
            )

        ent_event_specs: list[tuple[str, int, dict[str, Any]]] = []
        for eec, ev_span in entity_event_rows:
            cap_text = (eec.focused_caption or "").strip()
            if not cap_text:
                continue
            t_idx = len(text_items)
            text_items.append(cap_text)
            ent_event_specs.append(
                (
                    deterministic_point_id("entity_event_caption", eec.id),
                    t_idx,
                    {
                        "library_id": lib_id_str,
                        "video_id": vid_id_str,
                        "level": "entity_event",
                        "start_ms": int(ev_span.lower or 0),
                        "end_ms": int(ev_span.upper or 0),
                        "entity_ids": [str(eec.entity_id)],
                        "tags": [],
                    },
                )
            )

        encoded_batch = (
            await text_encoder.encode_hybrid(text_items)
            if text_items
            else None
        )

        # Build points for segments, entities_global, entities_events
        segment_points: list[dict[str, Any]] = []
        for pid, t_idx, vec_map, payload in segment_specs:
            vectors = dict(vec_map)
            if t_idx >= 0 and encoded_batch is not None:
                vectors["bge_m3"] = [float(x) for x in encoded_batch.dense[t_idx].tolist()]
                sp = encoded_batch.sparse[t_idx]
                if sp.indices:
                    vectors["bge_m3_sparse"] = _sparse_to_payload(sp)
            if vectors:
                segment_points.append({"id": pid, "vector": vectors, "payload": payload})

        entities_global_points: list[dict[str, Any]] = []
        if encoded_batch is not None:
            for pid, t_idx, payload in ent_global_specs:
                vecs: dict[str, Any] = {
                    "bge_m3": [float(x) for x in encoded_batch.dense[t_idx].tolist()]
                }
                sp = encoded_batch.sparse[t_idx]
                if sp.indices:
                    vecs["bge_m3_sparse"] = _sparse_to_payload(sp)
                entities_global_points.append({"id": pid, "vector": vecs, "payload": payload})

        entities_events_points: list[dict[str, Any]] = []
        if encoded_batch is not None:
            for pid, t_idx, payload in ent_event_specs:
                vecs = {
                    "bge_m3": [float(x) for x in encoded_batch.dense[t_idx].tolist()]
                }
                sp = encoded_batch.sparse[t_idx]
                if sp.indices:
                    vecs["bge_m3_sparse"] = _sparse_to_payload(sp)
                entities_events_points.append({"id": pid, "vector": vecs, "payload": payload})

        # Voices (256-d wespeaker)
        voices = list(
            (await session.scalars(select(Voice).where(Voice.video_id == video_id))).all()
        )
        voice_points: list[dict[str, Any]] = []
        for voice in voices:
            vec_list = await _load_vector_from_ref(object_store, voice.embedding_ref, 256)
            if vec_list is None:
                raw_cent = (voice.metadata_json or {}).get("centroid")
                if isinstance(raw_cent, list) and len(raw_cent) == 256:
                    arr = np.asarray(raw_cent, dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-12:
                        vec_list = [float(x) for x in (arr / norm).tolist()]
            if vec_list is None:
                continue
            voice_points.append(
                {
                    "id": deterministic_point_id("voice", voice.id),
                    "vector": {"wespeaker": vec_list},
                    "payload": {
                        "library_id": lib_id_str,
                        "video_id": vid_id_str,
                        "level": "voice",
                        "start_ms": int(voice.span.lower or 0),
                        "end_ms": int(voice.span.upper or 0),
                        "entity_ids": (
                            [str(voice.canonical_entity_id)]
                            if voice.canonical_entity_id is not None
                            else []
                        ),
                        "tags": [voice.speaker_cluster_id],
                    },
                }
            )

        # Faces (512-d arcface)
        faces = list(
            (
                await session.scalars(
                    select(FaceTrack).where(FaceTrack.video_id == video_id)
                )
            ).all()
        )
        face_points: list[dict[str, Any]] = []
        for face in faces:
            vec_list = await _load_vector_from_ref(object_store, face.embedding_ref, 512)
            if vec_list is None:
                continue
            face_points.append(
                {
                    "id": deterministic_point_id("face_track", face.id),
                    "vector": {"arcface": vec_list},
                    "payload": {
                        "library_id": lib_id_str,
                        "video_id": vid_id_str,
                        "level": "face",
                        "start_ms": int(face.span.lower or 0),
                        "end_ms": int(face.span.upper or 0),
                        "entity_ids": (
                            [str(face.canonical_entity_id)]
                            if face.canonical_entity_id is not None
                            else []
                        ),
                        "tags": [face.face_cluster_id] if face.face_cluster_id else [],
                    },
                }
            )

        # Objects (1152-d siglip) & ReID (512-d reid) from optional embedding refs
        objects = list(
            (
                await session.scalars(
                    select(ObjectTrack).where(ObjectTrack.video_id == video_id)
                )
            ).all()
        )
        object_points: list[dict[str, Any]] = []
        reid_points: list[dict[str, Any]] = []
        for obj in objects:
            first_traj = obj.trajectory[0] if obj.trajectory else {}
            obj_ref = (
                str(first_traj["embedding_ref"])
                if isinstance(first_traj, dict) and first_traj.get("embedding_ref")
                else None
            )
            reid_ref = (
                str(first_traj["reid_embedding_ref"])
                if isinstance(first_traj, dict) and first_traj.get("reid_embedding_ref")
                else None
            )
            obj_vec = await _load_vector_from_ref(
                object_store, obj_ref, active_manifest.vision_dim
            )
            if obj_vec is not None:
                object_points.append(
                    {
                        "id": deterministic_point_id("object_track", obj.id),
                        "vector": {"siglip": obj_vec},
                        "payload": {
                            "library_id": lib_id_str,
                            "video_id": vid_id_str,
                            "level": "object",
                            "start_ms": int(obj.span.lower or 0),
                            "end_ms": int(obj.span.upper or 0),
                            "entity_ids": (
                                [str(obj.canonical_entity_id)]
                                if obj.canonical_entity_id is not None
                                else []
                            ),
                            "tags": [obj.label] if obj.label else [],
                        },
                    }
                )
            reid_vec = await _load_vector_from_ref(object_store, reid_ref, 512)
            if reid_vec is not None:
                reid_points.append(
                    {
                        "id": deterministic_point_id("reid_track", obj.id),
                        "vector": {"reid": reid_vec},
                        "payload": {
                            "library_id": lib_id_str,
                            "video_id": vid_id_str,
                            "level": "reid",
                            "start_ms": int(obj.span.lower or 0),
                            "end_ms": int(obj.span.upper or 0),
                            "entity_ids": (
                                [str(obj.canonical_entity_id)]
                                if obj.canonical_entity_id is not None
                                else []
                            ),
                            "tags": [obj.label] if obj.label else [],
                        },
                    }
                )

        # Upsert all non-empty batches into Qdrant
        await q_index.upsert("segments", segment_points, batch_size=upsert_batch_size)
        await q_index.upsert(
            "entities_global", entities_global_points, batch_size=upsert_batch_size
        )
        await q_index.upsert(
            "entities_events", entities_events_points, batch_size=upsert_batch_size
        )
        await q_index.upsert("voices", voice_points, batch_size=upsert_batch_size)
        await q_index.upsert("faces", face_points, batch_size=upsert_batch_size)
        await q_index.upsert("objects", object_points, batch_size=upsert_batch_size)
        await q_index.upsert("reid", reid_points, batch_size=upsert_batch_size)

        elapsed_ms = max(0, round((time.perf_counter() - t_start) * 1000))
        metrics = {
            "segments": len(segment_points),
            "entities_global": len(entities_global_points),
            "entities_events": len(entities_events_points),
            "faces": len(face_points),
            "voices": len(voice_points),
            "objects": len(object_points),
            "reid": len(reid_points),
        }
        session.add(
            ModelRun(
                library_id=video.library_id,
                video_id=video.id,
                chunk_idx=0,
                stage="s6_index",
                model_name=active_manifest.text_model,
                status="success",
                duration_ms=elapsed_ms,
                params={"upsert_batch_size": upsert_batch_size},
                metrics=metrics,
            )
        )
        await session.execute(
            update(Video).where(Video.id == video_id).values(status="indexed")
        )
        await session.flush()

        return Stage6Result(
            video_id=video_id,
            segments_upserted=len(segment_points),
            entities_global_upserted=len(entities_global_points),
            entities_events_upserted=len(entities_events_points),
            faces_upserted=len(face_points),
            voices_upserted=len(voice_points),
            objects_upserted=len(object_points),
            reid_upserted=len(reid_points),
            duration_ms=elapsed_ms,
        )
    finally:
        if owned_bge:
            text_encoder.unload()
        if owned_qdrant:
            await q_index.aclose()


__all__ = [
    "Stage6Result",
    "run_stage6_upsert",
]
