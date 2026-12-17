from __future__ import annotations

import os
import uuid
from pathlib import Path

import httpx
import pytest

from apps.api.main import create_app
from apps.worker.adapters import DeterministicHashEmbedder
from apps.worker.adapters.enrichment import enrich_entity_external
from apps.worker.cctv import (
    CCTVTrackPoint,
    evaluate_cctv_rules,
    extract_license_plates,
    parse_wall_clock_and_camera,
)
from apps.worker.stages.s3_hierarchy import (
    GlobalSummarySpec,
    SceneSpec,
    build_entity_appearances_and_edges,
    run_s3_hierarchy,
)
from packages.core.config import Settings
from packages.core.db import (
    Entity,
    EntityTrack,
    Event,
    StageRun,
    Video,
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import LocalObjectStore
from packages.core.vector import QdrantVectorIndex


def test_cctv_wall_clock_plates_and_rules() -> None:
    dt, cam = parse_wall_clock_and_camera("cam_04_20261217_140500.mp4")
    assert cam == "cam_04"
    assert dt is not None and dt.hour == 14 and dt.minute == 5
    assert extract_license_plates("Vehicle KA01AB1234 exited") == ["KA01AB1234"]

    points = [
        # Person loitering inside zone for 16s AND crossing gate line
        CCTVTrackPoint("p1", "person", 0, 0.2, 0.2, 0.3, 0.4),
        CCTVTrackPoint("p1", "person", 8000, 0.4, 0.4, 0.5, 0.6),
        CCTVTrackPoint("p1", "person", 16000, 0.45, 0.65, 0.55, 0.8),
        # Left bag stationary for 22s
        CCTVTrackPoint("b1", "backpack", 0, 0.7, 0.7, 0.75, 0.75),
        CCTVTrackPoint("b1", "backpack", 22000, 0.7, 0.7, 0.75, 0.75),
    ]
    alerts = evaluate_cctv_rules(
        points,
        {
            "loitering_seconds": 15.0,
            "loitering_zone": {"x1": 0.15, "y1": 0.15, "x2": 0.85, "y2": 0.85},
            "left_object_seconds": 20.0,
            "line_crossing_lines": [{"name": "entry_gate", "p1": [0.1, 0.5], "p2": [0.9, 0.5]}],
        },
    )
    types = {a.rule_type for a in alerts}
    assert {"loitering", "line_crossing", "left_object"}.issubset(types)


def test_social_appearances_and_edges() -> None:
    e1, e2 = uuid.uuid4(), uuid.uuid4()
    vid = uuid.uuid4()
    tracks = [
        EntityTrack(video_id=vid, entity_id=e1, track_id="t1", label="person", frame_ms=100, x1=0.1, y1=0.1, x2=0.2, y2=0.4),
        EntityTrack(video_id=vid, entity_id=e2, track_id="t2", label="person", frame_ms=200, x1=0.5, y1=0.1, x2=0.6, y2=0.4),
        EntityTrack(video_id=vid, entity_id=e1, track_id="t1", label="person", frame_ms=5000, x1=0.1, y1=0.1, x2=0.2, y2=0.4),
    ]
    apps, edges = build_entity_appearances_and_edges(tracks)
    assert len(apps) == 3
    assert len(edges) == 1


@pytest.mark.asyncio
async def test_external_enrichment_mock() -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        if "themoviedb" in str(req.url):
            return httpx.Response(200, json={"results": [{"name": "Jane Doe", "known_for_department": "Acting", "popularity": 9.5}]})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as http:
        res = await enrich_entity_external("Jane Doe", Settings(tmdb_api_key="demo"), client=http)
    assert "tmdb" in res["sources"]
    assert res["tmdb"][0]["name"] == "Jane Doe"


class _FakeHierarchyLLM:
    async def group_scenes(self, events_payload):
        return [
            SceneSpec(
                start_pos=0,
                end_pos=max(0, len(events_payload) - 1),
                title="Main Entrance",
                summary="Alice and Bob walk past the gate.",
            )
        ]

    async def summarize_global(self, scenes_payload):
        return GlobalSummarySpec(
            global_summary="Two people meet near the gate.",
            themes=["arrival"],
            open_threads=[],
            chapters=[
                {
                    "title": "Chapter 1",
                    "summary": "Entrance sequence.",
                    "start_ms": 0,
                    "end_ms": 20000,
                }
            ],
            links=[],
        )


@pytest.mark.asyncio
async def test_phase4_hierarchy_graph_and_cctv_routes(tmp_path: Path) -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with Postgres + Qdrant running")

    settings = Settings(
        object_store_path=tmp_path / "objects",
        qdrant_collection=f"test_p4_{uuid.uuid4().hex[:8]}",
    )
    store = LocalObjectStore(settings.object_store_path)
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    app = create_app(settings=settings, session_factory=factory, object_store=store)

    vid = uuid.uuid4()
    e1, e2 = uuid.uuid4(), uuid.uuid4()

    try:
        async with session_scope(factory) as session:
            session.add(
                Video(
                    id=vid,
                    title="cam_04_20261217_140000.mp4",
                    content_hash=f"hash-{vid}",
                    duration_ms=20000,
                    domain="cctv",
                    status="searchable",
                )
            )
            session.add(Entity(id=e1, name="Alice", entity_type="person", color="#ef4444", is_named=True))
            session.add(Entity(id=e2, name="Bob", entity_type="person", color="#3b82f6", is_named=True))
            await session.flush()

            session.add(
                Event(
                    video_id=vid,
                    start_ms=0,
                    end_ms=20000,
                    caption="Alice and Bob near gate.",
                    ocr_text="KA01AB1234",
                )
            )
            for ts in (0, 8000, 16000):
                session.add(
                    EntityTrack(
                        video_id=vid,
                        entity_id=e1,
                        track_id="t1",
                        label="person",
                        frame_ms=ts,
                        x1=0.2,
                        y1=0.2 if ts < 16000 else 0.65,
                        x2=0.3,
                        y2=0.4 if ts < 16000 else 0.85,
                    )
                )
            session.add(
                EntityTrack(
                    video_id=vid,
                    entity_id=e2,
                    track_id="t2",
                    label="person",
                    frame_ms=100,
                    x1=0.5,
                    y1=0.2,
                    x2=0.6,
                    y2=0.4,
                )
            )
            run = StageRun(video_id=vid, stage="s3_hierarchy", status="leased")
            session.add(run)
            await session.flush()

            res = await run_s3_hierarchy(
                session,
                store,
                settings,
                run,
                hierarchy_llm=_FakeHierarchyLLM(),
                embedder=DeterministicHashEmbedder(dim=768),
                vector_index=qdrant,
            )
            assert res["scenes"] == 1
            assert res["chapters"] == 1
            assert res["entity_edges"] == 1
            assert res["cctv_alerts"] >= 2

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_h = await client.get(f"/videos/{vid}/hierarchy")
            assert r_h.status_code == 200
            assert r_h.json()["global_summary"] == "Two people meet near the gate."

            r_g = await client.get("/graph/social", params={"video_id": str(vid)})
            assert r_g.status_code == 200
            assert len(r_g.json()["edges"]) == 1

            r_app = await client.get(f"/entities/{e1}/appearances")
            assert r_app.status_code == 200
            assert len(r_app.json()["appearances"]) >= 1

            r_cctv = await client.get(f"/cctv/videos/{vid}/events")
            assert r_cctv.status_code == 200
            assert len(r_cctv.json()["events"]) >= 2
    finally:
        try:
            await qdrant._client.delete_collection(settings.qdrant_collection)
        except Exception:
            pass
        await qdrant.close()
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(Video).where(Video.id == vid))
            await session.execute(delete(Entity).where(Entity.id.in_([e1, e2])))
        await engine.dispose()
