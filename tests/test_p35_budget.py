import pytest

from indexer.worker.budget import Budget


async def test_catalog_and_jobs_release_the_library_before_response_send(monkeypatch):
    import httpx
    from sqlalchemy import event, select

    from indexer.api.main import create_app
    from indexer.db import tables as t
    from indexer.db.session import engine, settings
    from tools.seed import seed

    await seed()
    monkeypatch.setattr(settings, "auth_mode", "local")
    app = create_app()
    async with app.router.lifespan_context(app) as state:
        database = state["database"]
        checkouts = []
        event.listen(database.sync_engine, "checkout", lambda *args: checkouts.append(1))
        observed = []

        async def pause_send(scope, receive, send):
            scope["state"] = state.copy()

            async def deliver(message):
                if message["type"] == "http.response.body" and scope["path"].endswith(
                    ("/videos", "/jobs")
                ):
                    observed.append(database.pool.checkedout())
                    # An independent publisher must already be able to lock this row.
                    async with engine.begin() as other:
                        assert await other.scalar(
                            select(t.libraries.c.id)
                            .where(t.libraries.c.id == library)
                            .with_for_update(nowait=True)
                        )
                await send(message)

            await app(scope, receive, deliver)

        transport = httpx.ASGITransport(app=pause_send, client=("127.0.0.1", 5010))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            session = (
                (await client.post("/api/v1/local/session", headers={"X-Indexer": "1"}))
                .raise_for_status()
                .json()
            )
            library = session["memberships"][0]["id"]
            try:
                checkouts.clear()
                for path in ("videos", "jobs"):
                    response = await client.get(f"/api/v1/libraries/{library}/{path}")
                    assert response.status_code == 200 and "items" in response.json()
                assert observed == [0, 0]
                assert len(checkouts) == 2
            finally:
                await client.post("/api/v1/session/logout", headers={"X-CSRF": session["csrf"]})


async def test_worker_reuses_claim_connections_and_drains_on_cancel(monkeypatch):
    import asyncio
    from uuid import uuid4

    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    from indexer.worker import __main__ as worker

    monkeypatch.setenv("INDEXER_CPU_WORKERS", "2")
    opened, closed = [], []
    finished = asyncio.Event()
    lanes = set()
    claim = worker.claim

    async def empty(owner, **options):
        for _ in range(3):
            assert await claim(owner, job_id=uuid4(), **options) is None
        lanes.add(owner)
        if len(lanes) == 3:
            finished.set()
        await asyncio.Future()

    def on_connect(connection, record):
        opened.append(connection)

    def on_close(connection, record):
        closed.append(connection)

    monkeypatch.setattr(worker, "claim", empty)
    monkeypatch.setattr(worker, "sweep", lambda: asyncio.sleep(0))
    event.listen(Pool, "connect", on_connect)
    event.listen(Pool, "close", on_close)
    task = asyncio.create_task(worker.serve())
    try:
        await asyncio.wait_for(finished.wait(), timeout=15)
    finally:
        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            event.remove(Pool, "connect", on_connect)
            event.remove(Pool, "close", on_close)
    assert 1 <= len(opened) <= 3
    assert len(closed) == len(opened)


def test_api_reuses_connections_only_inside_one_lifespan(monkeypatch):
    import asyncio

    from fastapi.testclient import TestClient
    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    from indexer.api.main import create_app
    from indexer.db.session import settings
    from tools.seed import seed

    monkeypatch.setattr(settings, "auth_mode", "fixture")
    asyncio.run(seed())
    app = create_app()
    connections, closed = [], []

    def opened(connection, record):
        connections.append(connection)

    def disposed(connection, record):
        closed.append(connection)

    def login(client, role):
        response = client.post(
            "/api/v1/fixture/session", headers={"X-Indexer": "1"}, json={"alias": role}
        )
        return response.raise_for_status().json()

    event.listen(Pool, "connect", opened)
    event.listen(Pool, "close", disposed)
    try:
        for lifetime in (1, 2):
            with TestClient(app, client=("127.0.0.1", 1234)) as client:
                reviewer = login(client, "reviewer")
                assert client.get("/api/v1/session").json() == reviewer
                viewer = login(client, "viewer")
                assert client.get("/api/v1/session").json() == viewer
                assert reviewer["principal_id"] != viewer["principal_id"]
                stale = client.cookies["indexer"]
                client.post(
                    "/api/v1/session/logout", headers={"X-CSRF": viewer["csrf"]}
                ).raise_for_status()
                client.cookies.set("indexer", stale)
                assert client.get("/api/v1/session").status_code == 401
                assert len(connections) == lifetime and len(closed) == lifetime - 1
            assert closed == connections
    finally:
        event.remove(Pool, "connect", opened)
        event.remove(Pool, "close", disposed)


def test_object_acceleration_respects_short_jobs_memory_and_cpu_override(monkeypatch):
    from types import SimpleNamespace

    from tools import local_objects

    loaded = []
    provider = "CUDAExecutionProvider"

    def load(path):
        loaded.append(path.name)
        return SimpleNamespace(session=SimpleNamespace(get_providers=lambda: [provider]))

    monkeypatch.setattr(local_objects, "OnnxModel", load)
    monkeypatch.setattr(local_objects, "free_memory", lambda: 8192)
    monkeypatch.setenv("INDEXER_OBJECT_CPU", "1")
    assert local_objects.accelerator(60000) is None
    monkeypatch.delenv("INDEXER_OBJECT_CPU")
    assert local_objects.accelerator(5000) is None
    monkeypatch.setattr(local_objects, "free_memory", lambda: 900)
    assert local_objects.accelerator(60000) is None
    assert not loaded
    monkeypatch.setattr(local_objects, "free_memory", lambda: 8192)
    assert local_objects.accelerator(60000) is not None
    assert loaded == ["yolox.onnx"]
    provider = "CPUExecutionProvider"
    assert local_objects.accelerator(60000) is None

    def unavailable(path):
        raise ImportError

    monkeypatch.setattr(local_objects, "OnnxModel", unavailable)
    assert local_objects.accelerator(60000) is None


def test_scan_decoder_caps_in_flight_frames():
    from types import SimpleNamespace

    from indexer.media.video import configure_scan

    for width, height, limit in [(1920, 1080, 4), (3840, 2160, 2), (7680, 4320, 1)]:
        codec = SimpleNamespace(width=width, height=height)
        configure_scan(SimpleNamespace(codec_context=codec))
        assert codec.thread_type == "FRAME"
        assert codec.thread_count == limit


def test_indexing_loads_only_the_image_tower(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from indexer.providers import onnx

    models = []

    def load(path):
        models.append(path.name)
        return SimpleNamespace(run=lambda *_: [np.ones((1, 768))])

    monkeypatch.setattr(onnx, "session", load)
    encoder = onnx.Siglip(tmp_path)
    for _ in range(2):
        encoder.frames([Image.new("RGB", (320, 180))])
    assert models == ["vision_model_fp16.onnx"]


def test_scan_preserves_pixels_and_times_across_b_frames(tmp_path, monkeypatch):
    import subprocess

    from av.video.reformatter import VideoReformatter

    from indexer.media.decode import frames
    from indexer.worker.stages import vision

    path = tmp_path / "motion.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=480x270:r=30:d=3",
            "-c:v",
            "libx264",
            "-bf",
            "3",
            "-threads",
            "1",
            str(path),
        ],
        check=True,
    )

    def pixels(scan):
        return [
            (time, frame.pts, frame.to_ndarray().tobytes())
            for time, frame in frames(path, 300, 3000, allowed=(0, 3000), scan=scan)
        ]

    assert pixels(True) == pixels(False)
    created = []

    def scaler():
        created.append(True)
        return VideoReformatter()

    monkeypatch.setattr(vision, "VideoReformatter", scaler)
    result = list(vision.samples(path, 3000))
    assert len(result) > 3 and len(created) == 2

    class PerFrame:
        def reformat(self, frame, **kwargs):
            return frame.reformat(**kwargs)

    monkeypatch.setattr(vision, "VideoReformatter", PerFrame)
    assert list(vision.samples(path, 3000)) == result


@pytest.mark.parametrize("revoke", [False, True])
async def test_encoder_lifetime_spans_only_the_permitted_job(monkeypatch, revoke):
    from indexer.worker.stages import index

    calls = []

    async def progress(topic):
        calls.append(topic)
        if revoke and topic == "job.frames":
            raise PermissionError

    async def captions(texts, check):
        calls.append("captions")
        return [b"embedding"]

    async def vision(path, duration, check, cuts, *, sink):
        calls.append("vision")

    monkeypatch.setattr(index.captions, "encode", captions)
    monkeypatch.setattr(index.vision, "encode", vision)
    monkeypatch.setattr(index, "stop", lambda: calls.append("stop"))
    job = index.encode_features(["cue"], "clip", 1000, progress, set(), [])
    if revoke:
        with pytest.raises(PermissionError):
            await job
    else:
        assert await job == [b"embedding"]
    expected = ["job.embedding", "captions", "job.frames"]
    assert calls == expected + ([] if revoke else ["vision"]) + ["stop"]


def test_worker_releases_caption_model_before_loading_vision(monkeypatch):
    from src.indexer.providers import onnx
    from tools import local_rank

    owners = {"subtitle": object()}
    loads = []

    def model(root):
        assert not owners
        loads.append(root)
        return object()

    monkeypatch.setattr(local_rank, "check", lambda name: name)
    monkeypatch.setattr(onnx, "Siglip", model)
    monkeypatch.setattr(local_rank, "compare", lambda model, request: None)
    monkeypatch.setattr(local_rank, "free_memory", lambda: 10000)
    for _ in range(2):
        local_rank.encode(owners, "image", {"operation": "frames"})
    assert loads == ["image"]
    assert set(owners) == {"image"}


def test_reservation():
    budget = Budget(100, 20, 60)
    with budget.reserve("a", 50):
        with pytest.raises(BufferError), budget.reserve("a", 15):
            pass
        with budget.reserve("b", 30):
            with pytest.raises(BufferError), budget.reserve("c", 1):
                pass
            with budget.reserve("c", 20, interactive=True):
                assert budget.used == 100
    assert budget.used == 0


def test_residency_drops_other_encoder_under_pressure():
    from tools.local_rank import make_room

    image = object()
    models = {"image": image}
    make_room(models, "subtitle", 5000)
    assert models == {"image": image}
    make_room(models, "subtitle", 600)
    assert models == {}
    models["subtitle"] = object()
    make_room(models, "image", 0)
    assert not models


async def test_exact_picture_reuse_preserves_every_time(monkeypatch):
    import numpy as np

    from indexer.worker.stages import vision

    calls = []

    async def rank(request, times):
        calls.append(list(times))
        return np.asarray([[float(ms)] for ms in times], dtype="<f4")

    async def check():
        pass

    monkeypatch.setattr(vision, "rank", rank)
    monkeypatch.setattr(
        vision,
        "batches",
        lambda *_: (v for v in [([0, 200, 1000], ["a", "b", "a"]), ([2000, 3000], ["a", "b"])]),
    )
    result = await vision.encode(None, 4000, check)
    assert calls == [[0, 200]]
    assert [ms for times, _ in result for ms in times] == [0, 200, 1000, 2000, 3000]
    assert [n for _, buf in result for n in np.frombuffer(buf, dtype="<f4")] == [0, 200, 0, 0, 200]
    await vision.encode(None, 4000, check)
    assert len(calls) == 2


def test_scoring_equivalence_benchmark():
    from tools.score_bench import measure

    result = measure(count=257, rounds=1)
    assert result["top20_identical"]
    assert result["max_difference"] < 1e-6


@pytest.mark.parametrize("interrupt", [False, True])
async def test_prefetch_one_frame_batch_and_close_on_failure(monkeypatch, interrupt):
    import asyncio
    from threading import Event

    import numpy as np

    from indexer.worker.stages import vision

    prefetched = Event()
    closed = Event()
    decoded = []
    ranked = []

    def stream(*_):
        try:
            for i in range(4):
                decoded.append(i)
                if i == 1:
                    prefetched.set()
                yield [i * 1000], [str(i)]
        finally:
            closed.set()

    async def rank(request, times):
        if not ranked:
            assert await asyncio.to_thread(prefetched.wait, 1)
            assert decoded == [0, 1]
            if interrupt:
                raise RuntimeError("model unavailable")
        ranked.extend(times)
        return np.array([[1.0]], dtype="<f4")

    async def check():
        pass

    monkeypatch.setattr(vision, "batches", stream)
    monkeypatch.setattr(vision, "rank", rank)
    if interrupt:
        with pytest.raises(RuntimeError, match="model unavailable"):
            await vision.encode(None, 4000, check)
        assert decoded == [0, 1]
    else:
        await vision.encode(None, 4000, check)
        assert ranked == [0, 1000, 2000, 3000]
    assert closed.is_set()


async def test_cancelling_inference_joins_the_active_decoder(monkeypatch):
    import asyncio
    from threading import Event

    from indexer.worker.stages import vision

    busy, release, closed = Event(), Event(), Event()

    def stream(*_):
        try:
            yield [0], ["first"]
            busy.set()
            release.wait(4)
            yield [1], ["second"]
        finally:
            closed.set()

    async def rank(request, times):
        await asyncio.sleep(10)

    async def check():
        pass

    monkeypatch.setattr(vision, "batches", stream)
    monkeypatch.setattr(vision, "rank", rank)
    task = asyncio.create_task(vision.encode(None, 2000, check))
    try:
        assert await asyncio.to_thread(busy.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not closed.is_set()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()


def test_staging_spills_and_replays_losslessly_then_closes():
    from tempfile import SpooledTemporaryFile
    from uuid import uuid4

    import numpy as np

    from indexer.media.boundaries import hierarchy
    from indexer.worker.staging import FrameStage, OutlineStage

    rev = uuid4()
    embeddings = np.eye(768, dtype="<f4")[:3].tobytes()
    batch = ([0, 1000, 2000], embeddings)
    with SpooledTemporaryFile(max_size=1) as first, SpooledTemporaryFile(max_size=1) as second:
        frames = FrameStage(first)
        frames.append(batch)
        assert frames.count == 3
        assert list(frames) == list(frames) == [batch]
        outline = OutlineStage(second)
        outline.extend(hierarchy(rev, 3000, frames, [], "synthetic"))
        assert list(outline) == list(hierarchy(rev, 3000, [batch], [], "synthetic"))
        first.truncate(10)
        with pytest.raises(ValueError):
            list(frames)
        second.truncate(10)
        with pytest.raises(ValueError):
            list(outline)
    assert first.closed and second.closed


async def test_frame_writes_are_bounded_and_in_order(monkeypatch):
    from uuid import uuid4

    from indexer.worker.stages import vision

    monkeypatch.setattr(vision, "image_space", lambda: "synthetic")
    batches = []

    class DB:
        async def execute(self, statement, params=None):
            if params:
                batches.append([row["ordinal"] for row in params])

    class Job(dict):
        revision_id = uuid4()

    job = Job(library_id=uuid4(), tenant_id=uuid4())
    await vision.save(DB(), job, (([i], bytes(3072)) for i in range(257)))
    assert [len(batch) for batch in batches] == [128, 128, 1]
    assert [v for batch in batches for v in batch] == list(range(257))
