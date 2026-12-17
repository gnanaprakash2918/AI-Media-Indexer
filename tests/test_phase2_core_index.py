from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from apps.api.routes.search import rrf_fuse_hits
from apps.worker.adapters import (
    DeterministicHashEmbedder,
    FusedInput,
    TranscriptSegmentResult,
    TranscriptWord,
    detect_shot_cuts,
    l2_normalize,
    segment_events,
)
from apps.worker.stages.s1_core_index import run_s1_core_index
from eval.fixtures.make_timecode_video import build_vfr_timecode_video
from packages.core.config import Settings
from packages.core.db import (
    Chunk,
    MediaAsset,
    StageRun,
    Video,
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import LocalObjectStore
from packages.core.vector import QdrantVectorIndex, VectorSearchHit, deterministic_point_id


def test_l2_normalize_and_reject_nan() -> None:
    vecs = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0)
    with pytest.raises(ValueError, match="Non-finite"):
        l2_normalize(np.array([[np.nan, 1.0]], dtype=np.float32))


@pytest.mark.asyncio
async def test_deterministic_768d_embedder() -> None:
    emb = DeterministicHashEmbedder(dim=768)
    t_vecs = await emb.embed_texts(["red jacket opening door"])
    img = Image.new("RGB", (64, 64), (200, 40, 40))
    i_vecs = await emb.embed_images([img])
    a_vecs = await emb.embed_audio([np.zeros(3200, dtype=np.float32)])
    f_vecs = await emb.embed_fused([FusedInput(text="door", image=img)])
    for v in (t_vecs, i_vecs, a_vecs, f_vecs):
        assert v.shape == (1, 768)
        assert np.isclose(np.linalg.norm(v[0]), 1.0, atol=1e-5)


def test_shot_detection_and_sentinel_segmentation() -> None:
    dark = Image.new("RGB", (64, 36), (10, 10, 10))
    bright = Image.new("RGB", (64, 36), (240, 240, 240))
    frames = [dark, dark, bright, bright, bright]
    pts = [0, 1000, 2000, 3000, 4000]
    cuts = detect_shot_cuts(frames, pts)
    assert cuts == [2000]

    # 45s silent span with max_event_ms=30s splits cleanly via sentinel windows
    events = segment_events(
        chunk_start_ms=0,
        chunk_end_ms=45000,
        shot_cuts_ms=[2000],
        speech_spans_ms=[],
        frames=frames,
        frame_pts_ms=pts,
        max_event_ms=30000,
        sentinel_ms=15000,
    )
    assert events[0].start_ms == 0
    assert events[-1].end_ms == 45000
    assert all(e.end_ms > e.start_ms for e in events)


def test_rrf_fuse_hits_combines_vector_and_lexical() -> None:
    vid = uuid.uuid4()
    ev1 = uuid.uuid4()
    ev2 = uuid.uuid4()
    v_hits = [
        VectorSearchHit(
            point_id=deterministic_point_id(vid, "event", ev1),
            score=0.92,
            video_id=str(vid),
            event_id=str(ev1),
            level="event",
            start_ms=0,
            end_ms=5000,
            best_frame_ms=2500,
            payload={"modalities": ["fused", "visual"]},
        )
    ]
    sql_rows = [(ev2, vid, 6000, 9000, 7500, "give it back"), (ev1, vid, 0, 5000, 2500, "door")]
    fused = rrf_fuse_hits(v_hits, sql_rows, limit=10)
    assert fused[0].event_id == ev1
    assert "lexical" in fused[0].matched_modalities


class _FakeASR:
    async def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        offset_ms: int = 0,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[TranscriptSegmentResult]:
        return [
            TranscriptSegmentResult(
                start_ms=offset_ms + 500,
                end_ms=offset_ms + 2200,
                text="give it back now",
                language="en",
                words=[TranscriptWord(start_ms=offset_ms + 500, end_ms=offset_ms + 900, word="give")],
            )
        ]


@pytest.mark.asyncio
async def test_s1_core_index_with_postgres_and_qdrant(tmp_path: Path) -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with Postgres + Qdrant running")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    settings = Settings(
        object_store_path=tmp_path / "objects",
        qdrant_collection=f"test_events_{uuid.uuid4().hex[:8]}",
    )
    store = LocalObjectStore(settings.object_store_path)
    src = tmp_path / "sample.mp4"
    build_vfr_timecode_video(src, duration_s=4.0)

    vid = uuid.uuid4()
    chunk_id = uuid.uuid4()
    await store.put_file(f"videos/{vid}/proxy.mp4", src)

    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)

    try:
        async with session_scope(factory) as session:
            session.add(
                Video(
                    id=vid,
                    title="phase2-test",
                    content_hash=f"hash-{vid}",
                    duration_ms=4000,
                    has_video=True,
                    has_audio=False,
                    status="proxy_ready",
                )
            )
            await session.flush()
            session.add(
                MediaAsset(
                    video_id=vid,
                    asset_type="proxy",
                    object_key=f"videos/{vid}/proxy.mp4",
                    mime_type="video/mp4",
                )
            )
            session.add(
                Chunk(
                    id=chunk_id,
                    video_id=vid,
                    chunk_index=0,
                    start_ms=0,
                    end_ms=4000,
                    overlap_start_ms=0,
                    overlap_end_ms=4000,
                )
            )
            run = StageRun(video_id=vid, chunk_id=chunk_id, stage="s1_core_index", status="leased")
            session.add(run)
            await session.flush()

            res = await run_s1_core_index(
                session,
                store,
                settings,
                run,
                embedder=DeterministicHashEmbedder(dim=768),
                asr_engine=_FakeASR(),
                vector_index=qdrant,
            )
            assert res["events"] >= 1
            assert res["qdrant_points"] == res["events"]
    finally:
        try:
            await qdrant._client.delete_collection(settings.qdrant_collection)
        except Exception:
            pass
        await qdrant.close()
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(Video).where(Video.id == vid))
        await engine.dispose()
