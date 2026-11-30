from __future__ import annotations

import asyncio
import io
import socket
import uuid
import wave
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.main import create_app
from apps.encoders import EncoderServiceBackend, RemoteEncoderClient, create_encoder_app
from apps.worker.adapters.bge_m3 import BGEM3EncodedBatch, SparseVectorData
from apps.worker.cctv import (
    ReidVectorAdapter,
    build_day_partition_sql,
    build_day_partitioned_table_sql,
    detect_line_crossing_events,
    detect_loitering_events,
    enforce_retention_policy,
    ensure_day_partitions,
    extract_camera_id,
    extract_wall_clock_start,
    normalize_license_plate,
    plate_trigram_similarity,
    run_cctv_analytics,
    video_offset_to_wall_clock,
    wall_clock_to_video_offset_ms,
)
from apps.worker.cctv.partitioning import find_expired_partition_names
from apps.worker.scheduler import WORKER_POOLS, StageMajorScheduler, resolve_pool_stages
from packages.core.auth import (
    AuthError,
    decode_jwt_token,
    generate_api_key,
    hash_api_key,
    issue_jwt_token,
)
from packages.core.config import Settings
from packages.core.db.models import ChunkState, Library, Video
from packages.core.db.repos.chunk_repo import ChunkSpec, enqueue_chunks
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import LocalObjectStore
from packages.core.telemetry import TelemetryManager, percentile_ms
from packages.core.vector import QdrantVectorIndex


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)
QDRANT_AVAILABLE = _tcp_open("127.0.0.1", 6333)


class _StubSigLIP:
    def __init__(self) -> None:
        self.batch_calls: list[int] = []

    def encode_images(self, images: list[Any], *, batch_size: int | None = None) -> np.ndarray:
        del batch_size
        self.batch_calls.append(len(images))
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(len(images), 1152)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return vecs.astype(np.float16)

    def encode_text(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(len(texts))
        return [[1.0] + [0.0] * 1151 for _ in texts]


class _StubBGE:
    def __init__(self) -> None:
        self.batch_calls: list[int] = []

    def encode_texts(self, texts: list[str], *, batch_size: int | None = None) -> BGEM3EncodedBatch:
        del batch_size
        self.batch_calls.append(len(texts))
        dense = np.ones((len(texts), 1024), dtype=np.float32) / np.sqrt(1024.0)
        sparse = [SparseVectorData(indices=[10, 42], values=[0.8, 0.4]) for _ in texts]
        return BGEM3EncodedBatch(dense=dense, sparse=sparse)


class _StubCLAP:
    def __init__(self) -> None:
        self.batch_calls: list[int] = []

    def encode_audio_batch(self, waveforms: list[np.ndarray], *, sample_rate: int = 48000) -> np.ndarray:
        del sample_rate
        self.batch_calls.append(len(waveforms))
        arr = np.zeros((len(waveforms), 512), dtype=np.float16)
        arr[:, 0] = 1.0
        return arr

    def encode_text(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(len(texts))
        return [[1.0] + [0.0] * 511 for _ in texts]


@pytest.mark.asyncio
async def test_step91_batched_encoder_microservice_coalesces_concurrent_requests() -> None:
    siglip = _StubSigLIP()
    bge = _StubBGE()
    clap = _StubCLAP()
    backend = EncoderServiceBackend(
        siglip=siglip,
        bge_m3=bge,
        clap=clap,
        max_batch_size=16,
        max_wait_ms=25.0,
    )
    app = create_encoder_app(backend)

    # Create tiny synthetic PNG image and 0.1s WAV audio
    img = Image.new("RGB", (32, 32), color=(40, 120, 200))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_arr = np.asarray(img)

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(1600, dtype=np.int16).tobytes())
    wav_arr = np.zeros(1600, dtype=np.float32)

    await backend.start()
    try:
        transport = ASGITransport(app=app)
        async with RemoteEncoderClient("http://testserver", transport=transport) as client:
            # Fire 6 concurrent image requests + 5 concurrent text requests + 4 audio requests
            img_tasks = [client.encode_siglip_images([img_arr]) for _ in range(6)]
            bge_tasks = [client.encode_hybrid([f"concurrent query {i}"]) for i in range(5)]
            clap_tasks = [client.encode_clap_audio([wav_arr]) for _ in range(4)]

            img_res = await asyncio.gather(*img_tasks)
            bge_res = await asyncio.gather(*bge_tasks)
            clap_res = await asyncio.gather(*clap_tasks)
            stats = await client.fetch_stats()

        assert all(r.shape == (1, 1152) for r in img_res)
        assert all(r.dense.shape == (1, 1024) for r in bge_res)
        assert all(r.shape == (1, 512) for r in clap_res)

        queues = stats["queues"]
        assert queues["siglip_image"]["total_items"] == 6
        assert queues["siglip_image"]["total_batches"] < 6
        assert queues["bge_m3"]["total_items"] == 5
        assert queues["bge_m3"]["total_batches"] < 5
        assert queues["clap_audio"]["total_items"] == 4
        assert queues["clap_audio"]["total_batches"] < 4
    finally:
        await backend.stop()


def test_step92_worker_pools_and_multi_gpu_assignment() -> None:
    assert resolve_pool_stages("cpu-decode") == ("s0_proxy", "s2_events")
    assert resolve_pool_stages("gpu-audio") == ("s1b_audio",)
    assert resolve_pool_stages("gpu-visual") == ("s1a_visual", "s3_perception", "s5_cohesion", "s6_index")
    assert resolve_pool_stages("gpu-vlm") == ("s4_vlm",)
    assert resolve_pool_stages("llm-text") == ("s5_cohesion", "s6_index")
    assert set(WORKER_POOLS) == {"all", "cpu-decode", "gpu-audio", "gpu-visual", "gpu-vlm", "llm-text"}

    with pytest.raises(ValueError):
        resolve_pool_stages("unknown-pool")


def test_step93_jwt_api_key_auth_and_otel_metrics() -> None:
    lib_a = str(uuid.uuid4())
    lib_b = str(uuid.uuid4())
    secret = "super-secret-phase9-key"

    tok = issue_jwt_token(
        "alice@tenant-a",
        library_ids=[lib_a],
        secret=secret,
        issuer="ai-media-indexer",
    )
    principal = decode_jwt_token(tok, secret=secret, issuer="ai-media-indexer")
    assert principal.subject == "alice@tenant-a"
    assert principal.allows_library(lib_a) is True
    assert principal.allows_library(lib_b) is False

    expired = issue_jwt_token("bob", library_ids=[lib_a], secret=secret, ttl_seconds=-10)
    with pytest.raises(AuthError):
        decode_jwt_token(expired, secret=secret)

    raw_key, prefix, digest = generate_api_key()
    assert raw_key.startswith(prefix)
    assert hash_api_key(raw_key) == digest

    telemetry = TelemetryManager(service_name="phase9-test")
    telemetry.record_stage_rtf(stage="s1a_visual", pool="gpu-visual", elapsed_ms=150.0, media_duration_ms=1000)
    telemetry.record_gpu_utilization(device="cuda:0", utilization_pct=78.5, memory_used_mb=6144.0)
    telemetry.record_queue_depth(stage="s1a_visual", pending=4, running=2)
    for lat in [12.0, 20.0, 25.0, 35.0, 120.0]:
        telemetry.record_search_latency(route="sync", latency_ms=lat)

    snap = telemetry.snapshot()
    assert snap["stage_rtf"]["s1a_visual"]["last_rtf"] == pytest.approx(0.15)
    assert snap["gpu_utilization"]["cuda:0"]["utilization_pct"] == pytest.approx(78.5)
    assert snap["queue_depth"]["s1a_visual"]["pending"] == 4
    assert snap["search_latency"]["p50_ms"] == pytest.approx(25.0)
    assert snap["search_latency"]["p95_ms"] == pytest.approx(percentile_ms([12.0, 20.0, 25.0, 35.0, 120.0], 95.0))
    assert "worker.stage.rtf" in snap["otel_metrics"]
    assert "search.latency_ms" in snap["otel_metrics"]
    prom = telemetry.to_prometheus_text()
    assert "worker_stage_rtf" in prom
    assert "search_latency_p95_ms" in prom


@pytest.mark.asyncio
async def test_step93_tenant_isolation_middleware_blocks_cross_tenant_and_unauth(tmp_path: Path) -> None:
    lib_a = uuid.uuid4()
    lib_b = uuid.uuid4()
    secret = "phase9-middleware-secret"

    cfg = Settings(
        local_storage_path=tmp_path / "store",
        storage_backend="local",
        auth_enabled=True,
        jwt_secret=secret,
    )
    app = create_app(cfg)
    app.state.verify_manifest_on_startup = False
    app.state.static_api_keys = {
        "ami_key_a": {"subject": "service-a", "library_id": str(lib_a), "scopes": ["read", "write"]},
    }

    tok_a = issue_jwt_token("user-a", library_ids=[lib_a], secret=secret, issuer=cfg.jwt_issuer)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        # 1. Public health + otel endpoints open
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        r_otel = await client.get("/metrics/otel")
        assert r_otel.status_code == 200

        # 2. Unauthenticated library route rejected with 401
        r_unauth = await client.get(f"/libraries/{lib_a}/stats")
        assert r_unauth.status_code == 401

        # 3. Cross-tenant JWT rejected with 403
        r_cross = await client.get(
            f"/libraries/{lib_b}/stats",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert r_cross.status_code == 403

        # 4. Cross-tenant API key rejected with 403
        r_cross_key = await client.get(
            f"/libraries/{lib_b}/stats",
            headers={"X-API-Key": "ami_key_a"},
        )
        assert r_cross_key.status_code == 403

        # 5. Cross-tenant POST /feedback body scope rejected with 403
        r_fb = await client.post(
            "/feedback",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"library_id": str(lib_b), "action": "approve"},
        )
        assert r_fb.status_code == 403


def test_step94_cctv_profile_wall_clock_partitioning_plates_and_rules() -> None:
    cfg = Settings(profile_path=Path("profiles/cctv-profile.yaml"))
    cctv = cfg.profile_data["cctv"]
    assert cctv["enabled"] is True
    assert cctv["detection_fps"] == 5.0
    assert cctv["retention_days"] == 30
    assert cctv["day_partitioning"] is True

    # Wall clock extraction precedence: metadata -> filename -> clock_ocr
    dt_meta, src_meta = extract_wall_clock_start(
        container_tags={"creation_time": "2026-11-30T14:05:00Z"},
        filename="cam02_2025-01-01_00-00-00.mp4",
    )
    assert src_meta == "metadata"
    assert dt_meta == datetime(2026, 11, 30, 14, 5, 0, tzinfo=UTC)

    dt_file, src_file = extract_wall_clock_start(filename="gate01_20261130_081530.mp4")
    assert src_file == "filename"
    assert dt_file == datetime(2026, 11, 30, 8, 15, 30, tzinfo=UTC)
    assert extract_camera_id("gate01_20261130_081530.mp4") == "gate01"

    dt_ocr, src_ocr = extract_wall_clock_start(ocr_texts=["CAM 04  2026-11-30 21:44:10"])
    assert src_ocr == "clock_ocr"
    assert dt_ocr == datetime(2026, 11, 30, 21, 44, 10, tzinfo=UTC)

    assert video_offset_to_wall_clock(dt_file, 15_000) == datetime(2026, 11, 30, 8, 15, 45, tzinfo=UTC)
    assert wall_clock_to_video_offset_ms(dt_file, datetime(2026, 11, 30, 8, 16, 0, tzinfo=UTC)) == 30_000

    # Day partitioning DDL + retention identification
    parent_sql = build_day_partitioned_table_sql("cctv_rule_events_daily")
    assert "PARTITION BY RANGE (occurred_at)" in parent_sql
    part_sql = build_day_partition_sql("cctv_rule_events_daily", date(2026, 11, 30))
    assert "cctv_rule_events_daily_2026_11_30" in part_sql
    assert "2026-11-30T00:00:00+00:00" in part_sql
    expired = find_expired_partition_names(
        ["cctv_rule_events_daily_2026_10_01", "cctv_rule_events_daily_2026_11_25"],
        retention_days=30,
        reference_date=date(2026, 11, 30),
    )
    assert expired == ["cctv_rule_events_daily_2026_10_01"]

    # Plate normalization + trigram OCR similarity
    assert normalize_license_plate("ka-01 ab 1234") == "KA01AB1234"
    assert normalize_license_plate("HELLO") is None
    assert plate_trigram_similarity("KA01AB1234", "KA01AB1234") == 1.0
    assert plate_trigram_similarity("KA01AB1234", "KA01AB1239") > 0.5

    # Loitering & line crossing rule detection
    sample_tracks = [
        {
            "track_idx": 1,
            "label": "person",
            "trajectory": [
                {"t_ms": 0, "bbox": {"x1": 0.40, "y1": 0.25, "x2": 0.50, "y2": 0.40}},
                {"t_ms": 10000, "bbox": {"x1": 0.42, "y1": 0.45, "x2": 0.52, "y2": 0.60}},
                {"t_ms": 20000, "bbox": {"x1": 0.44, "y1": 0.55, "x2": 0.54, "y2": 0.70}},
            ],
        }
    ]
    loiter = detect_loitering_events(
        sample_tracks,
        captured_at=dt_file,
        zone=cctv["rules"]["loitering_zone"],
        min_dwell_ms=15_000,
        camera_id="gate01",
    )
    assert len(loiter) == 1
    assert loiter[0]["dwell_ms"] == 20_000

    crossings = detect_line_crossing_events(
        sample_tracks,
        captured_at=dt_file,
        lines=cctv["rules"]["line_crossing_lines"],
        camera_id="gate01",
    )
    assert len(crossings) == 1
    assert crossings[0]["metadata"]["line_name"] == "entry_gate"


@pytest.mark.asyncio
async def test_step92_concurrent_two_gpu_upload_priority_over_backfill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify two concurrent GPU workers honor upload > backfill priority and export OTel RTF."""
    from contextlib import asynccontextmanager

    from apps.worker import scheduler as sched_mod

    queue = [
        ChunkState(
            id=uuid.uuid4(),
            video_id=uuid.uuid4(),
            chunk_idx=0,
            stage="s1a_visual",
            stage_version="1",
            status="pending",
            priority=0,
            start_ms=0,
            end_ms=10_000,
        ),
        ChunkState(
            id=uuid.uuid4(),
            video_id=uuid.uuid4(),
            chunk_idx=0,
            stage="s1a_visual",
            stage_version="1",
            status="pending",
            priority=10,
            start_ms=0,
            end_ms=10_000,
        ),
        ChunkState(
            id=uuid.uuid4(),
            video_id=uuid.uuid4(),
            chunk_idx=1,
            stage="s1a_visual",
            stage_version="1",
            status="pending",
            priority=10,
            start_ms=10_000,
            end_ms=20_000,
        ),
    ]
    queue_lock = asyncio.Lock()

    class _FakeSession:
        async def scalar(self, *_args: Any, **_kwargs: Any) -> int:
            return sum(1 for c in queue if c.status == "pending")

    @asynccontextmanager
    async def _fake_session_scope(_factory: Any) -> Any:
        yield _FakeSession()

    async def _fake_claim_batch(
        _session: Any,
        stage: str,
        stage_version: str = "1",
        limit: int = 1,
        *,
        worker_id: str | None = None,
    ) -> list[ChunkState]:
        async with queue_lock:
            pending = [
                c
                for c in queue
                if c.stage == stage and c.stage_version == stage_version and c.status == "pending"
            ]
            pending.sort(key=lambda c: (-c.priority, c.chunk_idx))
            chosen = pending[:limit]
            for c in chosen:
                c.status = "running"
                c.worker_id = worker_id
            return chosen

    async def _fake_mark_done(_session: Any, chunk_id: uuid.UUID) -> None:
        async with queue_lock:
            for c in queue:
                if c.id == chunk_id:
                    c.status = "done"

    monkeypatch.setattr(sched_mod, "session_scope", _fake_session_scope)
    monkeypatch.setattr(sched_mod, "claim_batch", _fake_claim_batch)
    monkeypatch.setattr(sched_mod, "mark_done", _fake_mark_done)

    events: list[tuple[int, str, str]] = []
    telemetry = TelemetryManager(service_name="multi-gpu-test")

    async def _gpu_process(
        _session: AsyncSession,
        chunks: list[ChunkState],
        _model: Any,
        ctx: sched_mod.WorkerContext,
    ) -> list[uuid.UUID]:
        for c in chunks:
            events.append((c.priority, ctx.cuda_device or "", ctx.pool))
            await asyncio.sleep(0.02)
        return [c.id for c in chunks]

    handlers = {
        "s1a_visual": sched_mod.StageHandler(
            name="s1a_visual",
            process_batch=_gpu_process,
            batch_size=1,
        )
    }
    store = LocalObjectStore(tmp_path / "store")
    cfg = Settings(local_storage_path=tmp_path / "store", storage_backend="local")

    w0 = StageMajorScheduler(
        None,  # type: ignore[arg-type]
        store,
        settings=cfg,
        pool="gpu-visual",
        cuda_device="cuda:0",
        handlers=handlers,
        reclaim_stale_seconds=None,
        telemetry=telemetry,
    )
    w1 = StageMajorScheduler(
        None,  # type: ignore[arg-type]
        store,
        settings=cfg,
        pool="gpu-visual",
        cuda_device="cuda:1",
        handlers=handlers,
        reclaim_stale_seconds=None,
        telemetry=telemetry,
    )

    stats0, stats1 = await asyncio.gather(w0.run_once(), w1.run_once())
    assert (stats0.processed.get("s1a_visual", 0) + stats1.processed.get("s1a_visual", 0)) == 3
    assert {ev[1] for ev in events} == {"cuda:0", "cuda:1"}
    # First two claimed chunks must both be high-priority uploads (10), backfill (0) last
    assert [ev[0] for ev in events[:2]] == [10, 10]
    assert events[2][0] == 0
    snap = telemetry.snapshot()
    assert snap["stage_rtf"]["s1a_visual"]["count"] == 3


@pytest.mark.asyncio
@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Postgres not reachable on 127.0.0.1:5432")
async def test_phase9_gate_multi_gpu_priority_auth_audit_and_cctv_e2e(tmp_path: Path) -> None:
    """Gate: 2-GPU concurrent prioritized pools, tenant auth + audit_logs, and CCTV queries."""
    settings = Settings(
        local_storage_path=tmp_path / "object_store",
        storage_backend="local",
        profile_path=Path("profiles/cctv-profile.yaml"),
        auth_enabled=True,
        jwt_secret="gate-jwt-secret",
    )
    engine = create_engine(settings.postgres_dsn)
    session_factory = create_session_factory(engine)
    store = LocalObjectStore(settings.local_storage_path)

    lib_a_id = uuid.uuid4()
    lib_b_id = uuid.uuid4()
    vid_backfill_id = uuid.uuid4()
    vid_upload_id = uuid.uuid4()

    try:
        async with session_scope(session_factory) as session:
            session.add(Library(id=lib_a_id, name=f"p9-tenant-a-{lib_a_id.hex[:6]}", face_id_enabled=True))
            session.add(Library(id=lib_b_id, name=f"p9-tenant-b-{lib_b_id.hex[:6]}"))
            session.add(
                Video(
                    id=vid_backfill_id,
                    library_id=lib_a_id,
                    title="backfill_archive.mp4",
                    content_hash=f"bf-{vid_backfill_id.hex}",
                    duration_ms=20_000,
                    status="chunked",
                )
            )
            session.add(
                Video(
                    id=vid_upload_id,
                    library_id=lib_a_id,
                    title="cam03_20261130_090000.mp4",
                    content_hash=f"up-{vid_upload_id.hex}",
                    duration_ms=25_000,
                    captured_at=datetime(2026, 11, 30, 9, 0, 0, tzinfo=UTC),
                    camera_id="cam03",
                    status="chunked",
                )
            )
            await session.flush()

            await enqueue_chunks(
                session,
                vid_backfill_id,
                [ChunkSpec(chunk_idx=0, stage="s1a_visual", priority=0, start_ms=0, end_ms=20_000)],
            )
            await enqueue_chunks(
                session,
                vid_upload_id,
                [ChunkSpec(chunk_idx=0, stage="s1a_visual", priority=10, start_ms=0, end_ms=25_000)],
            )

        # Simulated 2-GPU worker pool draining concurrently with priority ordering
        claimed_order: list[tuple[str, int, str]] = []
        order_lock = asyncio.Lock()

        async def _fake_visual_handler(
            _session: AsyncSession,
            chunks: list[ChunkState],
            _model: Any,
            ctx: Any,
        ) -> list[uuid.UUID]:
            for ch in chunks:
                async with order_lock:
                    claimed_order.append((str(ch.video_id), ch.priority, ctx.cuda_device or ""))
                await asyncio.sleep(0.02)
            return [ch.id for ch in chunks]

        from apps.worker.scheduler import StageHandler

        gpu0 = StageMajorScheduler(
            session_factory,
            store,
            settings=settings,
            pool="gpu-visual",
            cuda_device="cuda:0",
            handlers={"s1a_visual": StageHandler(name="s1a_visual", process_batch=_fake_visual_handler, batch_size=1)},
            reclaim_stale_seconds=None,
        )
        gpu1 = StageMajorScheduler(
            session_factory,
            store,
            settings=settings,
            pool="gpu-visual",
            cuda_device="cuda:1",
            handlers={"s1a_visual": StageHandler(name="s1a_visual", process_batch=_fake_visual_handler, batch_size=1)},
            reclaim_stale_seconds=None,
        )
        await asyncio.gather(gpu0.run_once(), gpu1.run_once())
        assert len(claimed_order) == 2
        assert claimed_order[0][1] == 10  # upload prioritized ahead of backfill
        assert {item[2] for item in claimed_order} == {"cuda:0", "cuda:1"}

        # CCTV 5 fps analytics + plate OCR + ReID + rules
        class _StubDetector:
            async def detect_objects(self, frame: Any) -> list[dict[str, Any]]:
                del frame
                return [
                    {
                        "label": "car",
                        "confidence": 0.95,
                        "bbox": {"x1": 0.2, "y1": 0.3, "x2": 0.5, "y2": 0.6},
                    }
                ]

        class _StubPlateOCR:
            async def recognize_boxes(self, frame: Any, boxes: Any) -> list[dict[str, Any]]:
                del frame, boxes
                return [
                    {
                        "text": "KA 01 AB 7788",
                        "bbox": {"x1": 0.25, "y1": 0.5, "x2": 0.4, "y2": 0.56},
                        "confidence": 0.94,
                    }
                ]

        q_index = QdrantVectorIndex(url=settings.qdrant_url) if QDRANT_AVAILABLE else None
        if q_index is not None:
            await q_index.ensure_collections()

        async with session_scope(session_factory) as session:
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            cctv_res = await run_cctv_analytics(
                session,
                store,
                vid_upload_id,
                frames_with_ts=[(0, frame), (20000, frame)],
                detector=_StubDetector(),
                reid_encoder=ReidVectorAdapter(),
                plate_ocr=_StubPlateOCR(),
                qdrant_index=q_index,
                cctv_config=settings.profile_data["cctv"],
            )
            assert cctv_res.plate_spans >= 1
            assert cctv_res.reid_vectors >= 1

            created_parts = await ensure_day_partitions(session, start_day=date(2026, 11, 30), days_ahead=2)
            assert any("2026_11_30" in p for p in created_parts)
            await enforce_retention_policy(session, retention_days=30, reference_date=date(2026, 11, 30))

        # Verify API tenant auth + CCTV wall-clock + plate search + audit log
        app = create_app(settings)
        app.state.session_factory = session_factory
        app.state.object_store = store
        app.state.qdrant_index = q_index
        app.state.verify_manifest_on_startup = False

        tok_a = issue_jwt_token("sec-ops", library_ids=[lib_a_id], secret=settings.jwt_secret, issuer=settings.jwt_issuer)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            # Cross-tenant denied
            assert (
                await client.get(
                    f"/libraries/{lib_b_id}/cctv/search",
                    headers={"Authorization": f"Bearer {tok_a}"},
                )
            ).status_code == 403

            # CCTV wall-clock + trigram plate query passes
            r_cctv = await client.get(
                f"/libraries/{lib_a_id}/cctv/search",
                params={"plate": "KA01AB7789", "after": "2026-11-30T08:59:00Z", "before": "2026-11-30T09:05:00Z"},
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert r_cctv.status_code == 200
            data = r_cctv.json()
            assert any(h["plate"] == "KA01AB7788" for h in data["plate_hits"])

            # Faces endpoint logs to audit_logs
            r_faces = await client.get(
                f"/libraries/{lib_a_id}/faces",
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert r_faces.status_code == 200

            r_aud = await client.get(
                f"/libraries/{lib_a_id}/audit-logs",
                headers={"Authorization": f"Bearer {tok_a}"},
            )
            assert r_aud.status_code == 200
            actions = {item["action"] for item in r_aud.json()["logs"]}
            assert "cctv_search" in actions
            assert "face_cluster_list" in actions
    finally:
        await engine.dispose()
