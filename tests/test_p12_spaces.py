import pytest

from indexer.search.spaces import normalize, project, vector


def test_reuse():
    text, spans = normalize("Straße e\u0301")
    assert text == "strasse é" and spans[-1] == (7, 9)
    calls = []

    def encode(x):
        calls.append(x)
        return [0.2, 0.4]

    results = list(project(["a"] * 3, encode, 2))
    assert len(results) == 3 and calls == ["a"]
    for bad in ([0.5], [1, float("nan")]):
        with pytest.raises(ValueError):
            vector(bad, 2)


def test_dense_normalization_and_sparse_weights():
    import numpy as np
    import pytest

    from indexer.providers.onnx import sparse, unit

    np.testing.assert_allclose(unit([[3, 4]], 1, 2), [[0.6, 0.8]])
    for invalid in ([[0, 0]], [[float("nan"), 0]], [[1]], [[1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            unit(invalid, 1, 2)
    assert sparse([0, 8, 8, 1, 2, 3, 7], [2, 0.2, 0.3, 2, 2, 2, -1]) == {8: 0.3}
    with pytest.raises(ValueError):
        sparse([8], [float("inf")])


@pytest.mark.parametrize("channel,limit,size", [("image", 64, 768), ("text", 512, 1024)])
def test_overflow_windows_keep_tail_and_do_not_mix_other_rows(channel, limit, size):
    from types import SimpleNamespace

    import numpy as np

    from indexer.providers.onnx import BGE, Siglip

    def window(token, tail=()):
        return SimpleNamespace(ids=[token] * limit, attention_mask=[1] * limit, overflowing=tail)

    pieces = [window(4) for _ in range(16)] + [window(5)]
    tokenizer = SimpleNamespace(encode_batch=lambda _: [window(4, pieces), window(6)])
    sizes = []

    def run(outputs, inputs):
        ids = inputs["input_ids"]
        sizes.append(len(ids))
        assert ids.shape[1] == limit and 1 <= len(ids) <= 16
        dense = np.eye(7, size, dtype=np.float32)[ids[:, 0]]
        return [dense, np.ones((*ids.shape, 1))]

    model = SimpleNamespace(run=run)
    if channel == "image":
        encoder = Siglip(None)
        encoder.question_encoder = (tokenizer, model)
        vectors = encoder.questions(["overflow", "short"])
    else:
        encoder = BGE.__new__(BGE)
        encoder.tokenizer, encoder.model = tokenizer, model
        rows = encoder.encode(["overflow", "short", "overflow"])
        assert rows[0][1] == rows[2][1] == {4: 1, 5: 1} and rows[1][1] == {6: 1}
        vectors = np.stack([row[0] for row in rows[:2]])
    assert sum(sizes) == 19
    assert vectors.shape == (2, size) and np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert vectors[0, 4] > vectors[0, 5] > 0 and vectors[0, 6] == 0
    assert vectors[1, 6] == 1


async def test_worker_embeds_caption_tails_once_per_job_and_preserves_occurrences(monkeypatch):
    import numpy as np

    from indexer.providers.local import unpack
    from indexer.worker.stages import text

    batches = []
    checks = []

    async def check():
        checks.append(len(batches))

    async def rank(request, batch):
        assert request["samples"] == batch and 1 <= len(batch) <= 8
        assert len(checks) > len(batches)
        batches.append(batch)
        matrix = np.zeros((len(batch), 1024), dtype="<f4")
        for i, part in enumerate(batch):
            matrix[i, int("destination" in part)] = 1.0
        return matrix

    monkeypatch.setattr(text, "rank", rank)
    long = "departure " * 48 + "destination"
    cues = ["early", long, *map(str, range(13)), "early", long]
    vectors = await text.encode(cues, check)
    rows = unpack(b"".join(vectors), len(cues), 1024)
    assert rows[1, 1] > 0 and rows[1, 0] > 0
    assert vectors[:2] == vectors[-2:] and rows[0, 0] == 1
    inputs = [p for batch in batches for p in batch]
    assert inputs.count("early") == 1 and sum("destination" in p for p in inputs) == 1
    await text.encode(["early"], check)
    assert batches[-1] == ["early"]
