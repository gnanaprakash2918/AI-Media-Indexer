from __future__ import annotations

import asyncio
import io
import shutil
import subprocess
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from httpx import ASGITransport, AsyncClient

from apps.api.main import create_app
from apps.api.routes.ingest import get_db_session, get_object_store
from apps.worker.scheduler import (
    STAGE_ORDER,
    StageHandler,
    StageMajorScheduler,
    run_with_oom_backoff,
)
from apps.worker.stages.s0_proxy import (
    ProbeMetadata,
    build_sprites_vtt,
    compute_chunk_windows,
    probe_media,
    transcode_stage0_artifacts,
)
from packages.core.config import Settings
from packages.core.db.models import ChunkState, Library, Video, ms_range
from packages.core.ports import ObjectStore
from packages.core.storage import LocalObjectStore, S3ObjectStore


def _make_fake_s3_client() -> Any:
    buckets: dict[str, dict[str, bytes]] = {}

    class FakeS3Client:
        def head_bucket(self, *, Bucket: str) -> dict[str, Any]:
            if Bucket not in buckets:
                raise ClientError({"Error": {"Code": "404"}}, "HeadBucket")
            return {}

        def create_bucket(self, *, Bucket: str) -> dict[str, Any]:
            buckets.setdefault(Bucket, {})
            return {}

        def put_object(
            self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
        ) -> dict[str, Any]:
            del ContentType
            if Bucket not in buckets:
                raise ClientError({"Error": {"Code": "NoSuchBucket"}}, "PutObject")
            buckets[Bucket][Key] = Body
            return {}

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if Bucket not in buckets or Key not in buckets[Bucket]:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": io.BytesIO(buckets[Bucket][Key])}

        def upload_file(
            self, Filename: str, Bucket: str, Key: str, ExtraArgs: dict[str, Any] | None = None
        ) -> None:
            del ExtraArgs
            self.put_object(
                Bucket=Bucket,
                Key=Key,
                Body=Path(Filename).read_bytes(),
                ContentType="application/octet-stream",
            )

        def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
            data = self.get_object(Bucket=Bucket, Key=Key)["Body"].read()
            Path(Filename).write_bytes(data)

        def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if Bucket not in buckets or Key not in buckets[Bucket]:
                raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
            return {}

        def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            if Bucket in buckets:
                buckets[Bucket].pop(Key, None)
            return {}

    return FakeS3Client()


@pytest.mark.asyncio
async def test_local_object_store_roundtrip_and_safety(tmp_path: Path) -> None:
    store = LocalObjectStore(tmp_path / "store")
    assert isinstance(store, ObjectStore)

    await store.put_object("videos/1/data.bin", b"hello-world")
    assert await store.exists("videos/1/data.bin")
    assert await store.get_object("videos/1/data.bin") == b"hello-world"

    src = tmp_path / "src.txt"
    src.write_text("file-payload", encoding="utf-8")
    await store.put_file("videos/1/file.txt", src)
    dst = tmp_path / "out" / "dst.txt"
    await store.get_file("videos/1/file.txt", dst)
    assert dst.read_text(encoding="utf-8") == "file-payload"

    await store.delete_object("videos/1/data.bin")
    assert not await store.exists("videos/1/data.bin")
    with pytest.raises(FileNotFoundError):
        await store.get_object("videos/1/data.bin")

    with pytest.raises(ValueError):
        await store.put_object("../escape.txt", b"bad")


@pytest.mark.asyncio
async def test_s3_object_store_roundtrip(tmp_path: Path) -> None:
    store = S3ObjectStore(bucket="media-assets", client=_make_fake_s3_client())
    assert isinstance(store, ObjectStore)

    await store.put_object("k/a.bin", b"abc", content_type="application/octet-stream")
    assert await store.exists("k/a.bin")
    assert await store.get_object("k/a.bin") == b"abc"

    src = tmp_path / "in.txt"
    src.write_bytes(b"xyz")
    await store.put_file("k/b.txt", src)
    dst = tmp_path / "downloaded.txt"
    await store.get_file("k/b.txt", dst)
    assert dst.read_bytes() == b"xyz"

    await store.delete_object("k/a.bin")
    assert not await store.exists("k/a.bin")
    with pytest.raises(FileNotFoundError):
        await store.get_object("k/a.bin")


def test_compute_chunk_windows_and_sprites_vtt() -> None:
    assert compute_chunk_windows(10_000) == [(0, 0, 10_000)]
    assert compute_chunk_windows(600_000) == [(0, 0, 600_000)]

    thirty_min = compute_chunk_windows(1_800_000)
    assert thirty_min == [
        (0, 0, 600_000),
        (1, 595_000, 1_195_000),
        (2, 1_190_000, 1_790_000),
        (3, 1_785_000, 1_800_000),
    ]

    vtt = build_sprites_vtt(
        duration_ms=505_000,
        sheet_filenames=["sprites_0001.jpg", "sprites_0002.jpg"],
        tile_width=160,
        tile_height=90,
    )
    assert "WEBVTT" in vtt
    assert "00:00:00.000 --> 00:00:05.000\nsprites_0001.jpg#xywh=0,0,160,90" in vtt
    assert "00:08:20.000 --> 00:08:25.000\nsprites_0002.jpg#xywh=0,0,160,90" in vtt


def test_stage0_ffmpeg_probe_and_transcode_when_available(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            from apps.worker.stages.s0_proxy import _resolve_binary

            ffmpeg = _resolve_binary("ffmpeg")
        except FileNotFoundError:
            pytest.skip("ffmpeg not available")

    sample = tmp_path / "sample.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=640x360:r=15:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=6",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(sample),
        ],
        check=True,
        capture_output=True,
    )

    probe = probe_media(sample)
    assert isinstance(probe, ProbeMetadata)
    assert 5500 <= probe.duration_ms <= 6500
    assert probe.audio_track_count == 1
    assert probe.video_track_count == 1
    assert len(probe.sha256) == 64

    proxy, wav, sheets, vtt = transcode_stage0_artifacts(sample, tmp_path / "out", probe)
    assert proxy.exists() and proxy.stat().st_size > 0
    assert wav is not None and wav.exists() and wav.stat().st_size > 0
    assert len(sheets) == 1 and sheets[0].exists()
    assert vtt.exists() and "sprites_0001.jpg#xywh=" in vtt.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_oom_backoff_halves_batch_size() -> None:
    seen_sizes: list[int] = []

    async def flaky_fn(batch: list[int]) -> None:
        seen_sizes.append(len(batch))
        if len(batch) > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")

    await run_with_oom_backoff(list(range(6)), initial_batch_size=6, fn=flaky_fn)
    assert seen_sizes == [6, 3, 1, 1, 1, 1, 1, 1]


@pytest.mark.asyncio
async def test_scheduler_stage_order_and_unload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert STAGE_ORDER == (
        "s0_proxy",
        "s1b_audio",
        "s1a_visual",
        "s2_events",
        "s3_perception",
        "s4_vlm",
        "s5_cohesion",
        "s6_index",
    )

    events_log: list[str] = []
    vid = uuid.uuid4()
    queues: dict[str, list[ChunkState]] = {
        "s0_proxy": [ChunkState(id=uuid.uuid4(), video_id=vid, chunk_idx=0, stage="s0_proxy")],
        "s1b_audio": [ChunkState(id=uuid.uuid4(), video_id=vid, chunk_idx=0, stage="s1b_audio")],
    }

    async def fake_claim_batch(
        session: Any, stage: str, stage_version: str = "1", limit: int = 10, *, worker_id: str | None = None
    ) -> list[ChunkState]:
        del session, stage_version, worker_id
        q = queues.get(stage, [])
        batch, queues[stage] = q[:limit], q[limit:]
        return batch

    async def fake_mark_done(session: Any, chunk_id: uuid.UUID) -> None:
        del session
        events_log.append(f"done:{chunk_id}")

    monkeypatch.setattr("apps.worker.scheduler.claim_batch", fake_claim_batch)
    monkeypatch.setattr("apps.worker.scheduler.mark_done", fake_mark_done)

    @asynccontextmanager
    async def fake_scope(_factory: Any) -> Any:
        yield AsyncMock()

    monkeypatch.setattr("apps.worker.scheduler.session_scope", fake_scope)

    def _make_handler(stage_name: str) -> StageHandler:
        def _load() -> object:
            events_log.append(f"load:{stage_name}")
            return {"model": stage_name}

        def _unload(model: Any) -> None:
            del model
            events_log.append(f"unload:{stage_name}")

        async def _proc(session: Any, chunks: list[ChunkState], model: Any, ctx: Any) -> list[uuid.UUID]:
            del session, ctx
            assert model == {"model": stage_name}
            events_log.append(f"run:{stage_name}:{len(chunks)}")
            return [c.id for c in chunks]

        return StageHandler(
            name=stage_name,
            load_model=_load,
            unload_model=_unload,
            process_batch=_proc,
            batch_size=4,
        )

    handlers = {name: _make_handler(name) for name in ("s0_proxy", "s1b_audio")}
    scheduler = StageMajorScheduler(
        session_factory=AsyncMock(),
        object_store=LocalObjectStore(tmp_path),
        handlers=handlers,
        reclaim_stale_seconds=None,
    )
    stats = await scheduler.run_once()
    assert stats.processed == {"s0_proxy": 1, "s1b_audio": 1}
    assert events_log[0] == "load:s0_proxy"
    assert events_log[1] == "run:s0_proxy:1"
    assert events_log[3] == "unload:s0_proxy"
    assert events_log[4] == "load:s1b_audio"
    assert events_log[5] == "run:s1b_audio:1"
    assert events_log[7] == "unload:s1b_audio"


@pytest.mark.asyncio
async def test_ingest_route_unit_zero_ml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib_id = uuid.uuid4()
    store = LocalObjectStore(tmp_path / "api_store")
    inserted_videos: list[Video] = []
    enqueued: list[Any] = []

    class FakeSession:
        def add(self, obj: Any) -> None:
            if isinstance(obj, Video):
                inserted_videos.append(obj)

        async def get(self, model: Any, pk: Any) -> Any:
            if model is Library and pk == lib_id:
                return Library(id=lib_id, name="test-lib")
            return None

        async def scalar(self, _stmt: Any) -> Any:
            return None

        async def flush(self) -> None:
            return None

        async def commit(self) -> None:
            return None

    async def fake_enqueue(session: Any, video_id: uuid.UUID, chunks: Any) -> list[Any]:
        del session
        enqueued.append((video_id, list(chunks)))
        return list(chunks)

    monkeypatch.setattr("apps.api.routes.ingest.enqueue_chunks", fake_enqueue)

    application = create_app(Settings(storage_backend="local", local_storage_path=tmp_path))

    async def _override_db() -> Any:
        yield FakeSession()

    application.dependency_overrides[get_db_session] = _override_db
    application.dependency_overrides[get_object_store] = lambda: store

    async with AsyncClient(transport=ASGITransport(app=application), base_url="http://test") as client:
        resp = await client.post(
            f"/libraries/{lib_id}/videos",
            files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
    assert resp.status_code == 202
    body = resp.json()
    vid = uuid.UUID(body["video_id"])
    assert body["job_status"] == "pending"
    assert len(inserted_videos) == 1
    assert inserted_videos[0].id == vid
    assert await store.get_object(f"videos/{vid}/source.mp4") == b"fake-mp4-bytes"
    assert len(enqueued) == 1
    assert enqueued[0][1][0].stage == "s0_proxy"

    # Keep ms_range import verified for range usage
    assert ms_range(0, 100).lower == 0
    await asyncio.sleep(0)
