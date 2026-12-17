from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

import httpx
import pytest
from PIL import Image

from apps.api.agent import run_haven_agent, run_vrag_qa
from apps.api.main import create_app
from apps.api.retrieval import QueryPlanner, join_temporal_intervals, snap_hit_to_words
from apps.worker.adapters import DeterministicHashEmbedder
from packages.core.config import Settings
from packages.core.db import (
    Appearance,
    Entity,
    Event,
    TranscriptSegment,
    Video,
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.domain import SearchHit
from packages.core.storage import LocalObjectStore
from packages.core.vector import EventVectorPoint, QdrantVectorIndex, deterministic_point_id


def test_temporal_join_and_word_snap() -> None:
    vid = uuid.uuid4()
    h_a = [SearchHit(video_id=vid, start_ms=2000, end_ms=5000, score=0.8, snippet="warning")]
    h_b = [SearchHit(video_id=vid, start_ms=9000, end_ms=12000, score=0.9, snippet="door")]
    before = join_temporal_intervals(h_a, h_b, op="before")
    assert len(before) == 1
    assert "temporal_before" in before[0].matched_modalities
    assert join_temporal_intervals(h_a, h_b, op="after") == []
    assert len(join_temporal_intervals(h_a, h_b, op="within", within_ms=5000)) == 1

    snapped = snap_hit_to_words(
        SearchHit(video_id=vid, start_ms=0, end_ms=10000, score=0.9),
        [
            {"start_ms": 3200, "end_ms": 3600, "word": "invoice"},
            {"start_ms": 3700, "end_ms": 4100, "word": "missing"},
        ],
        "where is invoice",
    )
    assert snapped.start_ms == 2950
    assert snapped.end_ms == 3850


@pytest.mark.asyncio
async def test_query_planner_cache_and_fallback() -> None:
    planner = QueryPlanner(base_url="http://127.0.0.1:59999/v1")
    p1 = await planner.plan("red car", use_llm=True)
    p2 = await planner.plan("red car", use_llm=True)
    assert p1 == p2
    assert p1.visual == "red car"


@pytest.mark.asyncio
async def test_settings_hot_swap_mcp_and_a2a(tmp_path: Path) -> None:
    app = create_app(
        settings=Settings(object_store_path=tmp_path / "objects"),
        session_factory=lambda: None,  # type: ignore[arg-type]
        object_store=LocalObjectStore(tmp_path / "objects"),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_get = await client.get("/system/settings")
        assert r_get.status_code == 200
        assert r_get.json()["vllm_model"] == "google/gemma-4-12b"
        assert r_get.json()["embedding_dim"] == 768

        r_patch = await client.patch(
            "/system/settings",
            json={"vllm_base_url": "http://gpu-cluster:8000/v1", "vllm_model": "google/gemma-4-27b"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["vllm_base_url"] == "http://gpu-cluster:8000/v1"
        assert r_patch.json()["vllm_model"] == "google/gemma-4-27b"

        r_card = await client.get("/.well-known/agent.json")
        assert r_card.status_code == 200
        assert r_card.json()["authentication"]["schemes"] == []

        r_mcp = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert r_mcp.status_code == 200
        tool_names = {t["name"] for t in r_mcp.json()["result"]["tools"]}
        assert {"search_media", "ask_vrag", "investigate_haven", "name_entity"}.issubset(tool_names)


class _FakeHAVENPlanner:
    def __init__(self, vid: uuid.UUID) -> None:
        self.vid = str(vid)
        self.calls = 0

    async def next_action(self, *, system_prompt: str, user_prompt: str, step: int):
        self.calls += 1
        if step == 1:
            return {
                "thought": "Test Invariant B >50s guard first",
                "tool": "visual_inspect",
                "arguments": {"question": "red jacket?", "video_id": self.vid, "start_ms": 0, "end_ms": 90000},
            }
        if step == 2:
            return {
                "thought": "Narrow span <50s and visually confirm",
                "tool": "visual_inspect",
                "arguments": {"question": "red jacket?", "video_id": self.vid, "start_ms": 0, "end_ms": 5000},
            }
        return {
            "thought": "Confirmed visually",
            "tool": "finish",
            "arguments": {
                "answer": "Alice wears a red jacket at 00:02.",
                "citations": [{"video_id": self.vid, "start_ms": 0, "end_ms": 5000, "label": "red jacket"}],
            },
        }

    async def inspect_frames(self, *, question: str, frames) -> str:
        return "Yes, red jacket is clearly visible."


class _FakeRAGSynth:
    async def synthesize(self, *, question: str, context_blocks, frames) -> str:
        return f"Grounded answer from {len(context_blocks)} clips and {len(frames)} frames."


@pytest.mark.asyncio
async def test_phase5_live_search_sse_vrag_and_haven(tmp_path: Path) -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with Postgres + Qdrant running")

    settings = Settings(
        object_store_path=tmp_path / "objects",
        qdrant_collection=f"test_p5_{uuid.uuid4().hex[:8]}",
    )
    store = LocalObjectStore(settings.object_store_path)
    embedder = DeterministicHashEmbedder(dim=768)
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)

    vid = uuid.uuid4()
    ev_id = uuid.uuid4()
    ent_id = uuid.uuid4()

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 40, 40)).save(buf, format="WEBP")
    await store.put_bytes(f"videos/{vid}/keyframes/{ev_id}.webp", buf.getvalue())

    app = create_app(settings=settings, session_factory=factory, object_store=store)
    app.state.query_embedder = embedder
    app.state.qdrant_index = qdrant

    try:
        async with session_scope(factory) as session:
            session.add(
                Video(
                    id=vid,
                    title="phase5-test",
                    content_hash=f"hash-{vid}",
                    duration_ms=10000,
                    status="indexed",
                )
            )
            session.add(Entity(id=ent_id, name="Alice", entity_type="person", color="#ef4444", is_named=True))
            await session.flush()
            session.add(
                Event(
                    id=ev_id,
                    video_id=vid,
                    start_ms=0,
                    end_ms=5000,
                    best_frame_ms=2500,
                    caption="Alice opens the exit door.",
                    transcript_text="give it back",
                )
            )
            session.add(
                TranscriptSegment(
                    video_id=vid,
                    start_ms=1000,
                    end_ms=3000,
                    text="give it back",
                    words_json=[
                        {"start_ms": 1000, "end_ms": 1400, "word": "give"},
                        {"start_ms": 1500, "end_ms": 2000, "word": "back"},
                    ],
                )
            )
            session.add(Appearance(entity_id=ent_id, video_id=vid, start_ms=0, end_ms=5000))

        vec = (await embedder.embed_texts(["Alice opens the exit door give it back"]))[0].tolist()
        await qdrant.ensure_collection()
        await qdrant.upsert_points(
            [
                EventVectorPoint(
                    point_id=deterministic_point_id(vid, "event", ev_id),
                    video_id=str(vid),
                    event_id=str(ev_id),
                    level="event",
                    start_ms=0,
                    end_ms=5000,
                    best_frame_ms=2500,
                    domain="general",
                    language="en",
                    manifest_hash="test",
                    vectors={"fused": vec, "text": vec},
                )
            ]
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_quote = await client.post("/search", json={"query": '"give it back"'})
            assert r_quote.status_code == 200
            assert r_quote.json()["route_kind"] == "exact_quote"
            assert r_quote.json()["total"] >= 1

            r_sse = await client.get("/search/stream", params={"query": "Alice"})
            assert r_sse.status_code == 200
            assert "event: hits" in r_sse.text
            assert "event: done" in r_sse.text

        vrag_ans = await run_vrag_qa(
            "What did Alice say?",
            embedder=embedder,
            qdrant=qdrant,
            db_factory=factory,
            object_store=store,
            settings=settings,
            llm=_FakeRAGSynth(),
        )
        assert "Grounded answer" in vrag_ans.answer
        assert len(vrag_ans.citations) >= 1

        haven_res = await run_haven_agent(
            "Is Alice wearing a red jacket?",
            embedder=embedder,
            qdrant=qdrant,
            db_factory=factory,
            object_store=store,
            settings=settings,
            planner=_FakeHAVENPlanner(vid),
        )
        assert haven_res.visual_confirmed is True
        assert "Invariant B violation" in str(haven_res.steps[0].observation)
        assert "red jacket" in haven_res.answer
    finally:
        try:
            await qdrant._client.delete_collection(settings.qdrant_collection)
        except Exception:
            pass
        await qdrant.close()
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(Video).where(Video.id == vid))
            await session.execute(delete(Entity).where(Entity.id == ent_id))
        await engine.dispose()
