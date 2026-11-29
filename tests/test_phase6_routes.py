from __future__ import annotations

import io
import json
import socket
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image
from sqlalchemy import select

from apps.api.main import create_app
from apps.api.routes.ingest import get_db_session, get_object_store
from apps.api.routes.overlays import normalize_box
from packages.core.config import Settings
from packages.core.db.models import (
    CanonicalEntity,
    ChunkState,
    EvalQuery,
    Event,
    EventLink,
    FaceTrack,
    Feedback,
    Library,
    ObjectTrack,
    OcrSpan,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    ms_range,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import LocalObjectStore


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)


def _make_webp(color: tuple[int, int, int] = (40, 140, 200)) -> bytes:
    img = Image.new("RGB", (64, 36), color=color)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80)
    return buf.getvalue()


def _make_jpeg(color: tuple[int, int, int] = (20, 20, 20)) -> bytes:
    img = Image.new("RGB", (160, 90), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_normalize_box_handles_dicts_lists_and_pixel_coords() -> None:
    assert normalize_box({"x1": 0.1, "y1": 0.2, "x2": 0.5, "y2": 0.8}) == [0.1, 0.2, 0.5, 0.8]
    assert normalize_box([0.2, 0.3, 0.7, 0.9]) == [0.2, 0.3, 0.7, 0.9]
    assert normalize_box({"x1": 100, "y1": 50, "x2": 300, "y2": 150}, width=500, height=250) == [
        0.2,
        0.2,
        0.6,
        0.6,
    ]
    assert normalize_box({"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.25}) == [0.25, 0.25, 0.75, 0.5]
    assert normalize_box({"x1": 0.5, "y1": 0.5, "x2": 0.5, "y2": 0.9}) is None


@pytest.mark.asyncio
async def test_media_proxy_range_and_allowlist_unit(tmp_path: Path) -> None:
    lib_id = uuid.uuid4()
    other_lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    ev_id = uuid.uuid4()

    store = LocalObjectStore(tmp_path / "media_store")
    proxy_bytes = bytes(i % 256 for i in range(4096))
    await store.put_object(f"videos/{vid_id}/proxy.mp4", proxy_bytes, content_type="video/mp4")
    kf_bytes = _make_webp()
    await store.put_object(f"videos/{vid_id}/events/000000/kf_0.webp", kf_bytes, content_type="image/webp")
    vtt_bytes = b"WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nsprites_0001.jpg#xywh=0,0,160,90\n"
    await store.put_object(f"videos/{vid_id}/sprites/sprites.vtt", vtt_bytes, content_type="text/vtt")
    jpg_bytes = _make_jpeg()
    await store.put_object(f"videos/{vid_id}/sprites/sprites_0001.jpg", jpg_bytes, content_type="image/jpeg")

    video = Video(
        id=vid_id,
        library_id=lib_id,
        title="unit-video.mp4",
        content_hash="abc",
        duration_ms=5000,
        fps=30.0,
        width=640,
        height=360,
        proxy_key=f"videos/{vid_id}/proxy.mp4",
        sprites_key=f"videos/{vid_id}/sprites/sprites.vtt",
        status="indexed",
    )
    event = Event(
        id=ev_id,
        video_id=vid_id,
        span=ms_range(1000, 4000),
        event_idx=0,
        is_idle=False,
        keyframe_keys=[f"videos/{vid_id}/events/000000/kf_0.webp"],
        combined_text="sample",
    )

    class FakeSession:
        async def scalar(self, stmt: Any) -> Any:
            sql = str(stmt)
            params = stmt.compile().params
            vals = set(params.values())
            if "FROM events" in sql:
                return event if ev_id in vals and vid_id in vals else None
            if "FROM videos" in sql:
                return video if vid_id in vals and lib_id in vals else None
            return None

    app = create_app(Settings(storage_backend="local", local_storage_path=tmp_path))
    app.state.verify_manifest_on_startup = False

    async def _override_db() -> Any:
        yield FakeSession()

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_object_store] = lambda: store

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Full GET
        r_full = await client.get(f"/libraries/{lib_id}/videos/{vid_id}/proxy")
        assert r_full.status_code == 200
        assert r_full.headers["accept-ranges"] == "bytes"
        assert r_full.content == proxy_bytes

        # Single Range GET via Starlette FileResponse
        r_part = await client.get(
            f"/libraries/{lib_id}/videos/{vid_id}/proxy",
            headers={"Range": "bytes=100-199"},
        )
        assert r_part.status_code == 206
        assert r_part.headers["content-range"] == f"bytes 100-199/{len(proxy_bytes)}"
        assert r_part.content == proxy_bytes[100:200]

        # Out-of-bounds Range -> 416
        r_oob = await client.get(
            f"/libraries/{lib_id}/videos/{vid_id}/proxy",
            headers={"Range": "bytes=999999-"},
        )
        assert r_oob.status_code == 416

        # HEAD request
        r_head = await client.head(f"/libraries/{lib_id}/videos/{vid_id}/proxy")
        assert r_head.status_code == 200
        assert int(r_head.headers["content-length"]) == len(proxy_bytes)

        # Wrong library_id rejected (scoped strictly by video_id + library_id)
        r_wrong_lib = await client.get(f"/libraries/{other_lib_id}/videos/{vid_id}/proxy")
        assert r_wrong_lib.status_code == 404

        # Keyframe WebP & Sprites
        r_kf = await client.get(f"/libraries/{lib_id}/videos/{vid_id}/events/{ev_id}/keyframe")
        assert r_kf.status_code == 200
        assert r_kf.headers["content-type"] == "image/webp"
        assert r_kf.content == kf_bytes

        r_vtt = await client.get(f"/libraries/{lib_id}/videos/{vid_id}/sprites.vtt")
        assert r_vtt.status_code == 200
        assert "sprites_0001.jpg" in r_vtt.text

        r_sheet = await client.get(f"/libraries/{lib_id}/videos/{vid_id}/sprites/sprites_0001.jpg")
        assert r_sheet.status_code == 200
        assert r_sheet.content == jpg_bytes

        # Invalid sprite filename rejected
        r_bad_sheet = await client.get(f"/libraries/{lib_id}/videos/{vid_id}/sprites/secret.jpg")
        assert r_bad_sheet.status_code == 404


@pytest.mark.asyncio
async def test_feedback_route_unit_writes_and_promotes() -> None:
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    ev_id = uuid.uuid4()

    added: list[Any] = []
    lib = Library(id=lib_id, name="fb-lib")
    vid = Video(
        id=vid_id,
        library_id=lib_id,
        content_hash="h",
        duration_ms=10_000,
        status="indexed",
    )
    ev = Event(
        id=ev_id,
        video_id=vid_id,
        span=ms_range(2000, 5000),
        event_idx=0,
        is_idle=False,
        keyframe_keys=[],
        combined_text="hello",
    )

    class FakeSession:
        async def get(self, model: Any, pk: Any) -> Any:
            if model is Library and pk == lib_id:
                return lib
            if model is Event and pk == ev_id:
                return ev
            if model is Video and pk == vid_id:
                return vid
            return None

        async def scalar(self, stmt: Any) -> Any:
            sql = str(stmt)
            if "FROM videos" in sql:
                return vid
            return None

        def add(self, obj: Any) -> None:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if getattr(obj, "created_at", None) is None:
                obj.created_at = datetime.now(UTC)
            added.append(obj)

        async def flush(self) -> None:
            return None

        async def commit(self) -> None:
            return None

        async def refresh(self, _obj: Any) -> None:
            return None

    app = create_app(Settings(storage_backend="local"))
    app.state.verify_manifest_on_startup = False

    async def _override_db() -> Any:
        yield FakeSession()

    app.dependency_overrides[get_db_session] = _override_db

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Approve -> promotes to eval_queries
        r_app = await client.post(
            "/feedback",
            json={
                "library_id": str(lib_id),
                "video_id": str(vid_id),
                "event_id": str(ev_id),
                "query_text": "person speaking",
                "action": "approve",
                "start_ms": 2000,
                "end_ms": 5000,
                "modalities": ["vision", "speech"],
            },
        )
        assert r_app.status_code == 201
        d_app = r_app.json()
        assert d_app["action"] == "approve"
        assert d_app["rating"] == 1
        assert d_app["promoted_eval_query_id"] is not None

        # Nudged bounds -> promotes nudged span
        r_nudge = await client.post(
            "/feedback",
            json={
                "library_id": str(lib_id),
                "video_id": str(vid_id),
                "event_id": str(ev_id),
                "query_text": "person speaking",
                "action": "nudged",
                "start_ms": 2000,
                "end_ms": 5000,
                "nudged_start_ms": 2250,
                "nudged_end_ms": 4800,
            },
        )
        assert r_nudge.status_code == 201
        d_nudge = r_nudge.json()
        assert d_nudge["action"] == "nudge"
        assert d_nudge["span"] == {"start_ms": 2250, "end_ms": 4800}
        assert d_nudge["promoted_eval_query_id"] is not None

        # Reject -> writes feedback with rating=-1, does NOT promote
        r_rej = await client.post(
            "/feedback",
            json={
                "library_id": str(lib_id),
                "video_id": str(vid_id),
                "event_id": str(ev_id),
                "query_text": "wrong hit",
                "action": "reject",
                "start_ms": 2000,
                "end_ms": 5000,
            },
        )
        assert r_rej.status_code == 201
        d_rej = r_rej.json()
        assert d_rej["action"] == "reject"
        assert d_rej["rating"] == -1
        assert d_rej["promoted_eval_query_id"] is None

    fb_rows = [x for x in added if isinstance(x, Feedback)]
    eq_rows = [x for x in added if isinstance(x, EvalQuery)]
    assert len(fb_rows) == 3
    assert len(eq_rows) == 2
    assert eq_rows[1].gt_span.lower == 2250
    assert eq_rows[1].gt_span.upper == 4800


@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Live Postgres not reachable on localhost:5432")
@pytest.mark.asyncio
async def test_phase6_routes_live_postgres(tmp_path: Path) -> None:
    engine = create_engine()
    factory = create_session_factory(engine)
    store = LocalObjectStore(tmp_path / "live_p6_store")

    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    ent_id = uuid.uuid4()
    ev1_id = uuid.uuid4()
    ev2_id = uuid.uuid4()
    voice_id = uuid.uuid4()

    proxy_bytes = b"0123456789" * 100
    kf_bytes = _make_webp((10, 180, 90))
    await store.put_object(f"videos/{vid_id}/proxy.mp4", proxy_bytes, content_type="video/mp4")
    await store.put_object(f"videos/{vid_id}/events/000000/kf_0.webp", kf_bytes, content_type="image/webp")
    await store.put_object(
        f"videos/{vid_id}/chunks/0/visual_signals.json",
        json.dumps({"timestamps_ms": [1000, 2000], "ocr_boxes": [[], []]}).encode("utf-8"),
        content_type="application/json",
    )

    try:
        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"p6-live-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    title="p6-live.mp4",
                    content_hash=f"p6-{vid_id}",
                    duration_ms=10_000,
                    fps=30.0,
                    width=640,
                    height=360,
                    proxy_key=f"videos/{vid_id}/proxy.mp4",
                    status="indexed",
                )
            )
            await session.flush()
            session.add(
                ChunkState(video_id=vid_id, chunk_idx=0, stage="s1a_visual", status="done")
            )
            session.add(
                CanonicalEntity(
                    entity_id=ent_id,
                    library_id=lib_id,
                    video_id=vid_id,
                    name="Dr. Priya",
                )
            )
            await session.flush()
            session.add_all(
                [
                    Event(
                        id=ev1_id,
                        video_id=vid_id,
                        span=ms_range(1000, 5000),
                        event_idx=0,
                        is_idle=False,
                        keyframe_keys=[f"videos/{vid_id}/events/000000/kf_0.webp"],
                        caption_json={"visual_caption": "Dr. Priya demonstrates the battery."},
                        combined_text="Dr. Priya demonstrates the battery.",
                    ),
                    Event(
                        id=ev2_id,
                        video_id=vid_id,
                        span=ms_range(6000, 9000),
                        event_idx=1,
                        is_idle=False,
                        keyframe_keys=[],
                        combined_text="Next chart appears.",
                    ),
                ]
            )
            await session.flush()
            session.add(
                EventLink(
                    video_id=vid_id,
                    src_event_id=ev1_id,
                    dst_event_id=ev2_id,
                    link_type="temporal_next",
                    evidence="Continues demonstration",
                )
            )
            session.add(
                Voice(
                    id=voice_id,
                    video_id=vid_id,
                    canonical_entity_id=ent_id,
                    span=ms_range(0, 10_000),
                    speaker_cluster_id="SPEAKER_00",
                    display_name="Dr. Priya",
                )
            )
            await session.flush()
            session.add_all(
                [
                    SpeakerTurn(
                        video_id=vid_id,
                        voice_id=voice_id,
                        span=ms_range(1500, 4500),
                        speaker_cluster_id="SPEAKER_00",
                        confidence=0.94,
                    ),
                    TranscriptSegment(
                        video_id=vid_id,
                        voice_id=voice_id,
                        span=ms_range(1500, 4500),
                        segment_idx=0,
                        text="Look at the 00:00:02.000 marker.",
                        speaker_label="Dr. Priya",
                    ),
                    OcrSpan(
                        video_id=vid_id,
                        span=ms_range(2000, 3000),
                        kind="scene_text",
                        text="00:00:02.000",
                        bbox={"x1": 0.25, "y1": 0.4, "x2": 0.75, "y2": 0.6},
                        confidence=0.99,
                    ),
                    FaceTrack(
                        video_id=vid_id,
                        canonical_entity_id=ent_id,
                        span=ms_range(1000, 4000),
                        track_idx=0,
                        face_cluster_id="FACE_00",
                        representative_box={"x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.5},
                        trajectory=[
                            {"t_ms": 1000, "bbox": [0.1, 0.1, 0.3, 0.5]},
                            {"t_ms": 3000, "bbox": [0.3, 0.1, 0.5, 0.5]},
                        ],
                        confidence=0.91,
                    ),
                    ObjectTrack(
                        video_id=vid_id,
                        span=ms_range(2000, 4000),
                        track_idx=1,
                        label="battery",
                        representative_box={"x1": 0.6, "y1": 0.6, "x2": 0.8, "y2": 0.9},
                        confidence=0.88,
                    ),
                ]
            )

        app = create_app(Settings(storage_backend="local", local_storage_path=tmp_path))
        app.state.verify_manifest_on_startup = False
        app.state.engine = engine
        app.state.session_factory = factory
        app.state.object_store = store

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1) Proxy Range request
            r_proxy = await client.get(
                f"/libraries/{lib_id}/videos/{vid_id}/proxy",
                headers={"Range": "bytes=10-29"},
            )
            assert r_proxy.status_code == 206
            assert r_proxy.content == proxy_bytes[10:30]

            # 2) Overlays at t_ms=2000 (FaceTrack interpolated midpoint + ObjectTrack + OcrSpan + active speaker)
            r_ov = await client.get(
                f"/libraries/{lib_id}/videos/{vid_id}/overlays",
                params={"t_ms": 2000},
            )
            assert r_ov.status_code == 200
            ov = r_ov.json()
            assert ov["active_speaker"] == "Dr. Priya"
            assert len(ov["ocr_boxes"]) == 1
            assert ov["ocr_boxes"][0]["bbox"] == [0.25, 0.4, 0.75, 0.6]
            assert ov["ocr_boxes"][0]["text"] == "00:00:02.000"
            face_boxes = [tb for tb in ov["track_boxes"] if tb["kind"] == "face"]
            assert len(face_boxes) == 1
            assert face_boxes[0]["bbox"] == [0.2, 0.1, 0.4, 0.5]

            # 3) Event context for ResultCard
            r_ctx = await client.get(
                f"/libraries/{lib_id}/videos/{vid_id}/events/{ev1_id}/context"
            )
            assert r_ctx.status_code == 200
            ctx = r_ctx.json()
            assert ctx["best_box"] == [0.25, 0.4, 0.75, 0.6]
            assert len(ctx["evidence_lines"]) >= 2
            assert any(rm["event_id"] == str(ev2_id) for rm in ctx["related_moments"])

            # 4) Feedback -> promotes to eval_queries in Postgres
            r_fb = await client.post(
                "/feedback",
                json={
                    "library_id": str(lib_id),
                    "video_id": str(vid_id),
                    "event_id": str(ev1_id),
                    "query_text": "00:00:02.000",
                    "action": "nudge",
                    "start_ms": 1000,
                    "end_ms": 5000,
                    "nudged_start_ms": 1950,
                    "nudged_end_ms": 3050,
                    "modalities": ["ocr"],
                },
            )
            assert r_fb.status_code == 201
            promoted_id = uuid.UUID(r_fb.json()["promoted_eval_query_id"])

        async with session_scope(factory) as session:
            eq = await session.get(EvalQuery, promoted_id)
            assert eq is not None
            assert eq.query_text == "00:00:02.000"
            assert int(eq.gt_span.lower or 0) == 1950
            assert int(eq.gt_span.upper or 0) == 3050
            fb_cnt = len(
                (
                    await session.scalars(
                        select(Feedback).where(Feedback.library_id == lib_id)
                    )
                ).all()
            )
            assert fb_cnt == 1
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()
