import pytest

from indexer.worker.budget import Budget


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
