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
