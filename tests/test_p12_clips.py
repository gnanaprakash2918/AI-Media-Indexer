import base64
import io

import numpy as np
import pytest

from indexer.providers import clips
from indexer.worker.staging import FrameStage


def test_overlapping_clips_retain_the_tail_once_and_handle_short_media():
    assert list(clips.windows(1)) == [(0, 1)]
    assert list(clips.windows(4000)) == [(0, 4000)]
    assert list(clips.windows(6001)) == [(0, 4000), (2000, 6000), (4000, 6001)]
    assert list(clips.windows(291261))[-1] == (288000, 291261)
    assert clips.space("gemma") != clips.space("qwen")
    with pytest.raises(ValueError):
        clips.space("rerank")


def test_source_clock_uses_actual_frames_and_never_borrows_from_the_next_shot(monkeypatch):
    def decode(path, start, end, **kw):
        assert kw["allowed"] == (0, 6001)
        for tick in (0, 500, 1300, 1800, 2200, 3500, 4900, 5500, 6000):
            if start <= tick < end:
                yield tick, tick

    monkeypatch.setattr(clips, "frames", decode)
    monkeypatch.setattr(clips, "picture", lambda frame: str(frame))
    rows = list(clips.sample(None, 6001))
    assert rows[0] == (0, ["500", "1300", "2200", "3500"])
    assert rows[1] == (2000, ["2200", "3500", "3500", "5500"])
    assert rows[2][1][-1] == "6000"
    assert list(clips.sample(None, 6001, 2000)) == rows[1:2]


def test_vector_contract_rejects_malformed_or_cross_space_output():
    unit = np.eye(1, 768, dtype="<f4")

    def wire(x):
        return {"vectors": base64.b64encode(x.tobytes()).decode()}

    np.testing.assert_array_equal(clips.vectors(wire(unit), 1), unit)
    for x in [unit * 0, unit * np.nan, unit * 2, unit[:, :64]]:
        with pytest.raises(ValueError):
            clips.vectors(wire(x), 1)
    with pytest.raises(ValueError):
        clips.vectors(wire(unit), 2)


async def test_index_checks_policy_each_batch_and_stages_before_publication(monkeypatch):
    calls = []

    async def check():
        calls.append("checked")

    async def predict(self, data):
        assert calls[-1] == "checked"
        calls.append("predicted")
        count = len(data["clips"])
        return {"vectors": base64.b64encode(np.eye(count, 768, dtype="<f4").tobytes()).decode()}

    monkeypatch.setattr(clips.Encoder, "predict", predict)
    monkeypatch.setattr(
        clips, "sample", lambda *a: ((ms, ["x"] * 4) for ms, _ in clips.windows(13000))
    )
    stage = FrameStage(io.BytesIO())
    await clips.encode("gemma", None, 13000, check, stage)
    assert [ms for times, raw in stage for ms in times] == [0, 2000, 4000, 6000, 8000, 10000]
    assert calls.count("predicted") >= 2


def test_manifest_is_bound_to_exact_model_versions():
    for name in ("gemma", "qwen", "rerank"):
        spec = clips.manifest()[name]
        assert len(spec["revision"]) == 40
        assert len(spec["files"]["model.safetensors"]["oid"]) == 64
        assert all(
            "/" not in k and k.endswith((".safetensors", ".txt", ".json", ".model", ".jinja"))
            for k in spec["files"]
        )


async def test_model_publication_can_only_replace_its_own_revision_and_space():
    from uuid import uuid4

    from indexer.worker.stages.vision import save

    actor = {"library_id": uuid4(), "tenant_id": uuid4()}
    rev = uuid4()
    space = clips.space("gemma")
    calls = []

    class Sink:
        async def execute(self, statement, params=None):
            if params:
                for stored in params:
                    assert stored["revision_id"] == rev and stored["space"] == space
                    assert stored["tenant_id"] == actor["tenant_id"]
                calls.append("stored")
            else:
                assert set(statement.compile().params.values()) == {rev, space, *actor.values()}
                calls.append("deleted")

    await save(Sink(), actor, [([0], bytes(3072))], revision_id=rev, space=space)
    assert calls == ["deleted", "stored"]


async def test_revocation_stops_the_next_batch_before_inference(monkeypatch):
    calls = []

    async def check():
        if calls:
            raise PermissionError

    async def predict(self, request):
        calls.append(len(request["clips"]))
        return {"vectors": base64.b64encode(np.eye(2, 768, dtype="<f4")).decode()}

    monkeypatch.setattr(clips.Encoder, "predict", predict)
    monkeypatch.setattr(
        clips, "sample", lambda *a: ((ms, ["x"] * 4) for ms, _ in clips.windows(18000))
    )
    with pytest.raises(PermissionError):
        await clips.encode("gemma", None, 18000, check, FrameStage(io.BytesIO()))
    assert calls == [2]


def test_benchmark_reports_overlapping_hit_and_foil_without_logging_query():
    from tools.clip_bench import report

    matrix = np.eye(4, 768, dtype="<f4")
    query = matrix[1] + matrix[3] * 0.8
    assert report([([0, 2000, 4000, 6000], matrix.tobytes())], query, 5000, 8000) == {
        "best_start_ms": 2000,
        "score": 1.0,
        "expected_rank": 1,
        "unrelated_rank": 2,
    }
