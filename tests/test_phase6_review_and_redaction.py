from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from apps.api.main import create_app
from apps.worker.media.redactor import RedactRegion, apply_region_redaction, export_clip_with_redaction
from eval.fixtures.make_timecode_video import build_vfr_timecode_video
from packages.core.config import Settings
from packages.core.db import Event, Video, create_engine, create_session_factory, session_scope
from packages.core.storage import LocalObjectStore


def test_apply_region_redaction_modes() -> None:
    img = Image.new("RGB", (100, 100), (220, 40, 40))
    for mode in ("blur", "pixelate", "solid"):
        out = apply_region_redaction(
            img,
            [RedactRegion(x1=0.2, y1=0.2, x2=0.6, y2=0.6)],
            mode=mode,
        )
        assert out.size == (100, 100)
        if mode == "solid":
            arr = np.asarray(out)
            assert tuple(arr[40, 40]) == (15, 23, 42)


@pytest.mark.asyncio
async def test_export_clip_with_redaction(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "src.mp4"
    dst = tmp_path / "redacted.mp4"
    build_vfr_timecode_video(src, duration_s=2.0)
    await export_clip_with_redaction(
        src,
        dst,
        start_ms=0,
        end_ms=1500,
        regions=[RedactRegion(x1=0.1, y1=0.1, x2=0.4, y2=0.4)],
        redaction_mode="pixelate",
    )
    assert dst.exists() and dst.stat().st_size > 0


@pytest.mark.asyncio
async def test_review_split_merge_feedback_and_saved_searches(tmp_path: Path) -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with Postgres running")

    settings = Settings(object_store_path=tmp_path / "objects")
    store = LocalObjectStore(settings.object_store_path)
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    app = create_app(settings=settings, session_factory=factory, object_store=store)

    vid = uuid.uuid4()
    ev_id = uuid.uuid4()

    try:
        async with session_scope(factory) as session:
            session.add(Video(id=vid, title="p6-test", content_hash=f"hash-{vid}", duration_ms=10000))
            await session.flush()
            session.add(Event(id=ev_id, video_id=vid, start_ms=0, end_ms=10000, caption="Full clip"))

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_split = await client.post(f"/events/{ev_id}/split", json={"split_ms": 5000})
            assert r_split.status_code == 200
            second_id = r_split.json()["second_id"]

            r_merge = await client.post("/events/merge", json={"event_ids": [str(ev_id), second_id]})
            assert r_merge.status_code == 200
            assert r_merge.json()["end_ms"] == 10000

            r_fb = await client.post(
                "/feedback",
                json={"video_id": str(vid), "event_id": str(ev_id), "verdict": "correct", "query": "clip"},
            )
            assert r_fb.status_code == 201

            r_sv = await client.post("/saved-searches", json={"name": "Door check", "query": "exit door"})
            assert r_sv.status_code == 201
            saved_id = r_sv.json()["id"]
            assert any(s["id"] == saved_id for s in (await client.get("/saved-searches")).json())
            await client.delete(f"/saved-searches/{saved_id}")
    finally:
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(Video).where(Video.id == vid))
        await engine.dispose()
