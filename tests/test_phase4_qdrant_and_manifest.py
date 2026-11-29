from __future__ import annotations

import contextlib
import socket
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from qdrant_client import models
from sqlalchemy import select

from apps.api.main import create_app
from apps.worker.adapters import BGEM3Adapter
from apps.worker.scheduler import StageMajorScheduler
from apps.worker.stages._common import enqueue_stage6_index, save_npy_bytes
from apps.worker.stages.s6_upsert import run_stage6_upsert
from eval.phase4_gate import estimate_int8_segment_ram_bytes
from packages.core.config import (
    ManifestMismatchError,
    ModelManifest,
    Settings,
    manifest_from_settings,
    manifest_to_dict,
)
from packages.core.db.models import (
    AudioTag,
    CanonicalEntity,
    Chapter,
    ChunkState,
    EntityEventCaption,
    Event,
    FaceTrack,
    Library,
    ModelRun,
    Scene,
    Video,
    Voice,
    ms_range,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.ports import TextEncoder, VectorIndex
from packages.core.storage import LocalObjectStore
from packages.core.vector import (
    ALLOWED_PAYLOAD_FIELDS,
    COLLECTION_SPECS,
    FILTER_PAYLOAD_INDEXES,
    QdrantVectorIndex,
    deterministic_point_id,
    sanitize_filter_payload,
)


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)
QDRANT_AVAILABLE = _tcp_open("127.0.0.1", 6333)


def _make_fake_bge_m3() -> BGEM3Adapter:
    import torch

    class FakeTokenizer:
        cls_token_id = 0
        sep_token_id = 2
        pad_token_id = 1
        unk_token_id = 3
        eos_token_id = 2
        all_special_ids = (0, 1, 2, 3)

        def __call__(
            self,
            texts: list[str],
            *,
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 512,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            del padding, truncation, max_length, return_tensors
            rows: list[list[int]] = []
            masks: list[list[int]] = []
            for txt in texts:
                toks = [0] + [100 + (sum(ord(c) for c in w) % 900) for w in txt.split()[:6]] + [2]
                rows.append(toks)
            max_len = max(len(r) for r in rows)
            for r in rows:
                pad_len = max_len - len(r)
                masks.append([1] * len(r) + [0] * pad_len)
                r.extend([1] * pad_len)
            return {
                "input_ids": torch.tensor(rows, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }

    class FakeBackbone:
        def __call__(self, *, input_ids: Any, attention_mask: Any) -> Any:
            del attention_mask
            bsz, seq = input_ids.shape
            hidden = torch.zeros((bsz, seq, 1024), dtype=torch.float32)
            for b in range(bsz):
                for s in range(seq):
                    tid = int(input_ids[b, s].item())
                    hidden[b, s, tid % 1024] = 1.0 + 0.01 * s
                hidden[b, 0, 0] = 1.0
                hidden[b, 0, (int(input_ids[b, 1].item()) if seq > 1 else 1) % 1024] = 0.8
            return SimpleNamespace(last_hidden_state=hidden)

    sparse_head = torch.nn.Linear(1024, 1)
    with torch.no_grad():
        sparse_head.weight.fill_(0.5)
        sparse_head.bias.fill_(0.1)

    return BGEM3Adapter(
        tokenizer=FakeTokenizer(),
        model=FakeBackbone(),
        sparse_linear=sparse_head,
        device="cpu",
    )


@pytest.mark.asyncio
async def test_bge_m3_adapter_protocol_dense_and_sparse() -> None:
    pytest.importorskip("torch")
    adapter = _make_fake_bge_m3()
    assert isinstance(adapter, TextEncoder)

    empty = adapter.encode_batch([])
    assert empty.dense.shape == (0, 1024)
    assert empty.sparse == []

    batch = adapter.encode_batch(
        ["Speaker one explains solar power", "Camera pans across kitchen"]
    )
    assert batch.dense.shape == (2, 1024)
    assert batch.dense.dtype == np.float32
    norms = np.linalg.norm(batch.dense, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert len(batch.sparse) == 2
    for sp in batch.sparse:
        assert len(sp.indices) > 0
        assert len(sp.indices) == len(sp.values)
        assert sp.indices == sorted(sp.indices)
        # Special tokens (0, 1, 2, 3) excluded
        assert all(idx not in {0, 1, 2, 3} for idx in sp.indices)
        assert all(v > 0.0 for v in sp.values)

    dense_list = await adapter.encode_text(["hello world"])
    assert len(dense_list) == 1 and len(dense_list[0]) == 1024


def test_qdrant_schema_specs_quantization_payload_and_ram_estimate() -> None:
    assert set(COLLECTION_SPECS.keys()) == {
        "segments",
        "entities_global",
        "entities_events",
        "faces",
        "voices",
        "objects",
        "reid",
    }
    assert COLLECTION_SPECS["segments"].dense_vectors == {
        "siglip": 1152,
        "bge_m3": 1024,
        "clap": 512,
    }
    assert COLLECTION_SPECS["segments"].sparse_vectors == ("bge_m3_sparse",)
    assert COLLECTION_SPECS["entities_global"].dense_vectors == {"bge_m3": 1024}
    assert COLLECTION_SPECS["entities_events"].dense_vectors == {"bge_m3": 1024}
    assert COLLECTION_SPECS["faces"].dense_vectors == {"arcface": 512}
    assert COLLECTION_SPECS["voices"].dense_vectors == {"wespeaker": 256}
    assert COLLECTION_SPECS["objects"].dense_vectors == {"siglip": 1152}
    assert COLLECTION_SPECS["reid"].dense_vectors == {"reid": 512}

    assert set(FILTER_PAYLOAD_INDEXES.keys()) == {
        "library_id",
        "video_id",
        "level",
        "start_ms",
        "end_ms",
        "entity_ids",
        "tags",
    }
    assert ALLOWED_PAYLOAD_FIELDS == set(FILTER_PAYLOAD_INDEXES.keys())

    # Large text fields must be stripped by sanitize_filter_payload
    cleaned = sanitize_filter_payload(
        {
            "library_id": "lib-1",
            "video_id": "vid-1",
            "combined_text": "HUGE TEXT MUST NOT ENTER QDRANT",
            "caption_json": {"secret": "strip"},
            "start_ms": 1000,
        }
    )
    assert cleaned == {"library_id": "lib-1", "video_id": "vid-1", "start_ms": 1000}

    # Deterministic UUIDs from Postgres PKs
    pk = uuid.uuid4()
    assert deterministic_point_id("event", pk) == deterministic_point_id("event", pk)
    assert deterministic_point_id("event", pk) != deterministic_point_id("scene", pk)

    # 8-hour video (~7,300 points) slim int8 RAM estimate stays ~20 MB
    ram = estimate_int8_segment_ram_bytes(7300)
    assert 15.0 <= ram["estimated_total_ram_mb"] <= 26.0
    assert ram["unquantized_fp32_vectors_mb"] > ram["estimated_total_ram_mb"] * 3.0


@pytest.mark.skipif(not QDRANT_AVAILABLE, reason="Live Qdrant not reachable on localhost:6333")
@pytest.mark.asyncio
async def test_qdrant_live_collections_quantization_rescore_and_swap_alias() -> None:
    manifest = ModelManifest()
    async with QdrantVectorIndex(manifest=manifest) as q_index:
        assert isinstance(q_index, VectorIndex)
        cols = await q_index.ensure_all_collections()
        assert len(cols) == 7

        # Verify scalar int8 always_ram=True, on_disk=True, and all 7 payload indexes on segments
        seg_info = await q_index.client.get_collection("segments")
        vec_cfg = seg_info.config.params.vectors
        assert isinstance(vec_cfg, dict)
        assert vec_cfg["siglip"].size == 1152 and vec_cfg["siglip"].on_disk is True
        assert vec_cfg["bge_m3"].size == 1024 and vec_cfg["bge_m3"].on_disk is True
        assert vec_cfg["clap"].size == 512 and vec_cfg["clap"].on_disk is True
        assert seg_info.config.quantization_config is not None
        assert seg_info.config.quantization_config.scalar.type == models.ScalarType.INT8
        assert seg_info.config.quantization_config.scalar.always_ram is True
        assert set(FILTER_PAYLOAD_INDEXES.keys()).issubset(
            set((seg_info.payload_schema or {}).keys())
        )

        # Verify swap_alias zero-downtime collection upgrade
        uid = uuid.uuid4().hex[:8]
        col_v1 = f"test_voices_v1_{uid}"
        col_v2 = f"test_voices_v2_{uid}"
        alias = f"test_voices_alias_{uid}"
        try:
            await q_index.ensure_collection(COLLECTION_SPECS["voices"], physical_name=col_v1)
            await q_index.ensure_collection(COLLECTION_SPECS["voices"], physical_name=col_v2)

            v1 = [1.0] + [0.0] * 255
            v2 = [0.0, 1.0] + [0.0] * 254
            await q_index.upsert(
                col_v1,
                [{"id": deterministic_point_id("voice", "v1"), "vector": {"wespeaker": v1}, "payload": {"level": "voice"}}],
            )
            await q_index.upsert(
                col_v2,
                [{"id": deterministic_point_id("voice", "v2"), "vector": {"wespeaker": v2}, "payload": {"level": "voice"}}],
            )

            await q_index.ensure_alias(col_v1, alias)
            hits_v1 = await q_index.search(alias, v1, limit=1, using="wespeaker", rescore=True)
            assert len(hits_v1) == 1
            assert hits_v1[0]["id"] == deterministic_point_id("voice", "v1")

            await q_index.swap_alias(col_v1, col_v2, alias)
            hits_v2 = await q_index.search(alias, v2, limit=1, using="wespeaker", rescore=True)
            assert len(hits_v2) == 1
            assert hits_v2[0]["id"] == deterministic_point_id("voice", "v2")
        finally:
            with contextlib.suppress(OSError, ValueError):
                await q_index.client.update_collection_aliases(
                    change_aliases_operations=[
                        models.DeleteAliasOperation(
                            delete_alias=models.DeleteAlias(alias_name=alias)
                        )
                    ]
                )
            await q_index.client.delete_collection(col_v1)
            await q_index.client.delete_collection(col_v2)


@pytest.mark.skipif(
    not (POSTGRES_AVAILABLE and QDRANT_AVAILABLE),
    reason="Live Postgres (5432) and Qdrant (6333) required",
)
@pytest.mark.asyncio
async def test_phase4_stage6_upsert_idempotent_and_manifest_lock_boot_refusal(
    tmp_path: Path,
) -> None:
    engine = create_engine()
    factory = create_session_factory(engine)
    store = LocalObjectStore(tmp_path / "p4_store")
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    ent_id = uuid.uuid4()
    ev_active_id = uuid.uuid4()
    ev_idle_id = uuid.uuid4()
    scene_id = uuid.uuid4()
    chap_id = uuid.uuid4()
    voice_id = uuid.uuid4()
    face_id = uuid.uuid4()

    bge = _make_fake_bge_m3()
    q_index = QdrantVectorIndex()

    try:
        # Store SigLIP, CLAP, Voice, Face vectors in ObjectStore
        vis_vecs = np.zeros((4, 1152), dtype=np.float16)
        vis_vecs[:, 0] = 1.0
        await store.put_object(
            f"videos/{vid_id}/chunks/0/frames_1fps.npy",
            save_npy_bytes(vis_vecs),
        )
        await store.put_object(
            f"videos/{vid_id}/chunks/0/visual_signals.json",
            b'{"timestamps_ms":[0,1000,2000,3000],"motion_energy":[0,0.2,0.2,0.2],"ocr_boxes":[[],[],[],[]]}',
        )
        clap_vecs = np.zeros((2, 512), dtype=np.float16)
        clap_vecs[:, 1] = 1.0
        await store.put_object(
            f"videos/{vid_id}/chunks/0/audio_clap.npy",
            save_npy_bytes(clap_vecs),
        )
        await store.put_object(
            f"videos/{vid_id}/chunks/0/audio_signals.json",
            b'{"window_spans_ms":[[0,2000],[2000,4000]],"tags":[]}',
        )
        voice_vec = np.zeros((256,), dtype=np.float32)
        voice_vec[3] = 1.0
        await store.put_object(
            f"videos/{vid_id}/voices/spk_000.npy",
            save_npy_bytes(voice_vec),
        )
        face_vec = np.zeros((512,), dtype=np.float32)
        face_vec[4] = 1.0
        await store.put_object(
            f"videos/{vid_id}/faces/face_0.npy",
            save_npy_bytes(face_vec),
        )

        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"p4-lib-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    title="p4-demo.mp4",
                    content_hash=f"p4-{vid_id}",
                    duration_ms=4000,
                    status="captioned",
                )
            )
            await session.flush()
            session.add_all(
                [
                    ChunkState(video_id=vid_id, chunk_idx=0, stage="s1a_visual", status="done"),
                    ChunkState(video_id=vid_id, chunk_idx=0, stage="s1b_audio", status="done"),
                    Chapter(
                        id=chap_id,
                        video_id=vid_id,
                        chapter_idx=0,
                        span=ms_range(0, 4000),
                        title="Intro Chapter",
                        summary="Opening remarks",
                    ),
                    Scene(
                        id=scene_id,
                        video_id=vid_id,
                        chapter_id=chap_id,
                        scene_idx=0,
                        span=ms_range(0, 4000),
                        title="Main Desk",
                        summary="Host speaks at desk",
                    ),
                    CanonicalEntity(
                        entity_id=ent_id,
                        library_id=lib_id,
                        video_id=vid_id,
                        name="Alice",
                        entity_type="person",
                        aliases=["SPEAKER_00"],
                        summary="Host wearing blue blazer",
                    ),
                    Event(
                        id=ev_idle_id,
                        video_id=vid_id,
                        scene_id=scene_id,
                        span=ms_range(0, 1500),
                        event_idx=0,
                        is_idle=True,
                    ),
                    Event(
                        id=ev_active_id,
                        video_id=vid_id,
                        scene_id=scene_id,
                        span=ms_range(1500, 4000),
                        event_idx=1,
                        is_idle=False,
                        caption_json={"visual_caption": "Alice speaks at desk."},
                        combined_text="SPEAKER_00 (blue blazer)\nHello world\nAlice speaks at desk.",
                    ),
                    EntityEventCaption(
                        entity_id=ent_id,
                        event_id=ev_active_id,
                        video_id=vid_id,
                        focused_caption="Alice points at slide deck",
                    ),
                    Voice(
                        id=voice_id,
                        video_id=vid_id,
                        canonical_entity_id=ent_id,
                        span=ms_range(1500, 3800),
                        speaker_cluster_id="spk_000",
                        embedding_ref=f"videos/{vid_id}/voices/spk_000.npy",
                    ),
                    FaceTrack(
                        id=face_id,
                        video_id=vid_id,
                        canonical_entity_id=ent_id,
                        span=ms_range(1500, 3900),
                        face_cluster_id="face_0",
                        embedding_ref=f"videos/{vid_id}/faces/face_0.npy",
                    ),
                    AudioTag(
                        video_id=vid_id,
                        span=ms_range(1600, 3500),
                        label="Speech",
                    ),
                ]
            )
            await session.flush()

        # Run Stage 6 twice to verify idempotency and deterministic UUIDs
        async with session_scope(factory) as session:
            res1 = await run_stage6_upsert(
                session, store, vid_id, qdrant_index=q_index, bge_adapter=bge
            )
        async with session_scope(factory) as session:
            res2 = await run_stage6_upsert(
                session, store, vid_id, qdrant_index=q_index, bge_adapter=bge
            )

        assert res1.segments_upserted == 3  # 1 active event + 1 scene + 1 chapter (idle skipped)
        assert res1.entities_global_upserted == 1
        assert res1.entities_events_upserted == 1
        assert res1.voices_upserted == 1
        assert res1.faces_upserted == 1
        assert res2.segments_upserted == res1.segments_upserted

        # Verify no duplicate points for video_id in segments
        vid_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="video_id", match=models.MatchValue(value=str(vid_id))
                )
            ]
        )
        scrolled, _ = await q_index.client.scroll(
            collection_name="segments",
            scroll_filter=vid_filter,
            limit=20,
            with_payload=True,
        )
        assert len(scrolled) == 3
        ev_pid = deterministic_point_id("event", ev_active_id)
        ev_pt = next(p for p in scrolled if str(p.id) == ev_pid)
        assert set((ev_pt.payload or {}).keys()).issubset(ALLOWED_PAYLOAD_FIELDS)
        assert "combined_text" not in (ev_pt.payload or {})
        assert ev_pt.payload is not None and ev_pt.payload["tags"] == ["Speech"]
        assert str(ent_id) in ev_pt.payload["entity_ids"]

        # Verify scheduler execution of s6_index stage
        async with session_scope(factory) as session:
            assert await enqueue_stage6_index(session, vid_id) is True

        handlers = StageMajorScheduler(
            session_factory=factory,
            object_store=store,
            reclaim_stale_seconds=None,
        ).handlers
        handlers["s6_index"].load_model = lambda: bge
        handlers["s6_index"].unload_model = lambda _m: None
        sched = StageMajorScheduler(
            session_factory=factory,
            object_store=store,
            handlers=handlers,
            reclaim_stale_seconds=None,
            verify_manifest_on_start=True,
        )
        stats = await sched.run_once()
        assert stats.processed["s6_index"] == 1

        async with session_scope(factory) as session:
            lib_row = await session.get(Library, lib_id)
            assert lib_row is not None
            assert lib_row.model_manifest == manifest_to_dict(ModelManifest())
            runs = list(
                (
                    await session.scalars(
                        select(ModelRun).where(
                            ModelRun.video_id == vid_id, ModelRun.stage == "s6_index"
                        )
                    )
                ).all()
            )
            assert len(runs) >= 2

        # Phase 4 Gate: Mismatched model_manifest MUST refuse boot without deleting data!
        bad_settings = Settings(
            profile_data={
                "models": {
                    "vision_encoder": {"model": "google/siglip-so400m-patch14-384", "dim": 1152},
                    "text_encoder": {"model": "intfloat/multilingual-e5-large", "dim": 1024},
                    "audio_encoder": {"model": "laion/larger_clap_music_and_speech", "dim": 512},
                }
            }
        )
        assert manifest_from_settings(bad_settings).text_model == "intfloat/multilingual-e5-large"

        bad_sched = StageMajorScheduler(
            session_factory=factory,
            object_store=store,
            settings=bad_settings,
            handlers=handlers,
            reclaim_stale_seconds=None,
            verify_manifest_on_start=True,
        )
        with pytest.raises(ManifestMismatchError):
            await bad_sched.run_once()

        # Also test FastAPI startup refusal on mismatched manifest
        bad_app = create_app(bad_settings)
        bad_app.state.session_factory = factory
        bad_app.state.qdrant_index = q_index
        with pytest.raises(ManifestMismatchError):
            async with bad_app.router.lifespan_context(bad_app):
                pass

        # Confirm zero data was deleted in Postgres or Qdrant after mismatch refusal
        async with session_scope(factory) as session:
            still_lib = await session.get(Library, lib_id)
            assert still_lib is not None
            still_vid = await session.get(Video, vid_id)
            assert still_vid is not None and still_vid.status == "indexed"
        scrolled_after, _ = await q_index.client.scroll(
            collection_name="segments",
            scroll_filter=vid_filter,
            limit=20,
        )
        assert len(scrolled_after) == 3
    finally:
        vid_filter_cleanup = models.Filter(
            must=[
                models.FieldCondition(
                    key="video_id", match=models.MatchValue(value=str(vid_id))
                )
            ]
        )
        lib_filter_cleanup = models.Filter(
            must=[
                models.FieldCondition(
                    key="library_id", match=models.MatchValue(value=str(lib_id))
                )
            ]
        )
        for col in ("segments", "entities_events", "voices", "faces", "objects", "reid"):
            if await q_index.client.collection_exists(col):
                await q_index.client.delete(
                    collection_name=col,
                    points_selector=models.FilterSelector(filter=vid_filter_cleanup),
                    wait=True,
                )
        if await q_index.client.collection_exists("entities_global"):
            await q_index.client.delete(
                collection_name="entities_global",
                points_selector=models.FilterSelector(filter=lib_filter_cleanup),
                wait=True,
            )
        await q_index.aclose()

        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()
