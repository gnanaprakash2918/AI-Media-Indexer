from uuid import uuid4

import numpy as np
import pytest


def test_reappearing_speakers_keep_every_span_and_skip_unreliable_turns():
    from indexer.media.grouping import samples

    def turn(key, start, end, overlap=False, uncertain=False):
        return {
            "key": key,
            "start_ms": start,
            "end_ms": end,
            "overlap": overlap,
            "uncertain": uncertain,
        }

    keys, rows = samples(
        "voice",
        [
            turn("a", 0, 1300),
            turn("a", 3000, 7000),
            turn("b", 300000, 302000),
            turn("short", 7200, 7999),
            turn("mixed", 1000, 3000, True),
            turn("unknown", 10000, 14000, uncertain=True),
        ],
    )
    assert keys == ["a", "b"]
    assert rows[0]["start_ms"] == 3000
    assert rows[0]["spans"] == [(0, 1300), (3000, 7000)]
    assert rows[1]["start_ms"] == 300000


def test_face_uses_measured_high_quality_landmarks_and_full_time_range():
    from indexer.media.grouping import samples

    box = {"xyxy": [0.1, 0.2, 0.7, 0.8], "tb": [1, 90000]}
    keys, rows = samples(
        "face",
        [
            {
                "key": "first",
                "start_ms": 0,
                "end_ms": 2200,
                "uncertain": False,
                "detections": [
                    {"pts": 0, "score": 0.81, "box": box},
                    {"pts": 180000, "score": 0.98, "box": box},
                ],
            }
        ],
    )
    assert keys == ["first"]
    assert rows[0]["start_ms"] == 2000 and rows[0]["box"] == box
    assert rows[0]["spans"] == [(0, 2200)]


def test_automatic_groups_across_windows_and_beyond_first_512_reject_any_overlap():
    from tools.track_compare import clusters

    rows = [{"start_ms": i * 300000, "end_ms": i * 300000 + 1800} for i in range(516)]
    vec = np.array([1.0, 0.0])
    vectors = [vec, *([None] * 512), vec, vec, vec]
    rows[0]["spans"] = [(0, 1800), (513 * 300000, 513 * 300000 + 1500)]
    rows[513]["end_ms"] = 516 * 300000
    assert clusters(rows, vectors, 0.65) == [[0, 514, 515]]


def test_automatic_groups_exclude_ambiguous_and_invalid_measurements():
    from tools.track_compare import clusters

    rows = [{"start_ms": i * 2000, "end_ms": i * 2000 + 1300} for i in range(5)]
    vec = [
        np.array([1.0, 0]),
        np.array([0.0, 1.0]),
        np.array([1.0, 1.0]),
        np.array([np.nan, 1]),
        None,
    ]
    assert clusters(rows, vec, 0.65) == []


def test_automatic_assignment_rejects_bad_model_results():
    from indexer.media.grouping import assignments

    for result in ([[0, 1], [0, 2]], [[0, -1]], [[2, 3]], [[True, 0]], [[0]], None):
        with pytest.raises(ValueError):
            assignments(result, ["a", "b", "c"])
    assert assignments([[0, 2]], ["a", "b", "c"]) == [["a", "c"]]


def test_automatic_group_provenance_retains_original_track_labels():
    from indexer.media.grouping import corrections

    session = uuid4()
    tracks = {i: {"id": uuid4(), "label": f"Face {i}", "session_id": session} for i in range(1, 5)}
    values = list(
        corrections({"library_id": uuid4(), "tenant_id": uuid4()}, tracks, [[1, 3], [2, 4]])
    )
    assert len(values) == 4
    assert values[0]["patch"]["group"] == values[1]["patch"]["group"] != values[2]["patch"]["group"]
    assert [v["patch"]["original"] for v in values] == ["Face 1", "Face 3", "Face 2", "Face 4"]
    assert all(v["actor"] == session and v["reason_code"] == "automatic" for v in values)
    assert all(v["expected_revision"] == 0 and v["new_revision"] == 1 for v in values)


async def test_auto_grouping_rechecks_permission_after_inference_and_never_sends_names(monkeypatch):
    import json
    from types import SimpleNamespace

    from indexer.domain.errors import Conflict
    from indexer.media import grouping

    rows = [
        {
            "key": f"private-{i}",
            "start_ms": i * 4000,
            "end_ms": i * 4000 + 2000,
            "uncertain": False,
            "label": "private label",
        }
        for i in range(2)
    ]
    calls = []

    async def check():
        calls.append("allowed")
        if len(calls) == 2:
            raise Conflict

    async def launch(*args, **kwargs):
        assert args[5] == "automatic"
        assert set(args[6:]) <= {"--wespeaker", "--corroborate"}

        async def communicate(data):
            assert b"private" not in data and len(json.loads(data)) == 2
            return b"[[0,1]]", None

        return SimpleNamespace(communicate=communicate, returncode=0)

    monkeypatch.setattr(grouping, "available", lambda kind: False)
    with pytest.raises(grouping.ComparisonUnavailable):
        await grouping.compare("voice", "fixture", rows, check)
    assert calls == []
    monkeypatch.setattr(grouping, "available", lambda kind: True)
    monkeypatch.setattr(grouping.asyncio, "create_subprocess_exec", launch)
    with pytest.raises(Conflict):
        await grouping.compare("voice", "fixture", rows, check)
    assert len(calls) == 2
    assert await grouping.compare("voice", "fixture", rows, check) == [["private-0", "private-1"]]


def test_grouping_keeps_manual_edits_possible_at_the_cluster_size_limit():
    from tools.track_compare import clusters

    rows = [{"start_ms": i, "end_ms": i + 1} for i in range(1002)]
    vectors = [np.array([1.0, 0])] * len(rows)
    assert [len(g) for g in clusters(rows, vectors, 0.65)] == [1000, 2]


def test_api_preloads_comparison_handlers_before_first_request():
    from indexer.api.routes import tracks

    assert callable(tracks.track_compare.compare)
    assert callable(tracks.auto_groups.run)


@pytest.mark.parametrize(
    ("result", "reason", "exit_code"),
    [
        (TimeoutError(), "timeout", None),
        (OSError("private path"), "process", None),
        ((4, b""), "process", 4),
        ((0, b"not json"), "invalid", None),
    ],
)
async def test_grouping_failure_classifies_without_private_details(
    monkeypatch, result, reason, exit_code
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from indexer.media import grouping

    rows = [
        {"key": i, "start_ms": i * 3000, "end_ms": i * 3000 + 1200, "uncertain": False}
        for i in range(2)
    ]

    async def launch(*args, **kwargs):
        async def communicate(data):
            if isinstance(result, Exception):
                raise result
            return result[1], None

        return SimpleNamespace(
            communicate=communicate, returncode=0 if isinstance(result, Exception) else result[0]
        )

    monkeypatch.setattr(grouping, "available", lambda _: True)
    monkeypatch.setattr(grouping.asyncio, "create_subprocess_exec", launch)
    with pytest.raises(grouping.ComparisonUnavailable) as raised:
        await grouping.compare("voice", "fixture", rows, AsyncMock())
    assert str(raised.value) == reason
    assert raised.value.exit_code == exit_code


def test_main_voice_turn_bounds_repeated_labels_and_overlap():
    from tools.main_voices import turns

    observed = []

    def encode(a, b):
        observed.append((a, b))
        return np.array([1.0, 2.0])

    rows = turns(
        [
            (0, 799, "A"),
            (800, 1600, "A"),
            (2000, 35000, "A"),
            (36000, 38000, "B"),
            (37000, 39000, "A"),
        ],
        encode,
        0,
        39000,
    )
    assert observed == [(800, 1600), (2000, 32000)]
    assert rows[:2] == [["A", 800, 1600, False], ["A", 2000, 32000, False]]
    assert all(x[0].startswith("uncertain-") and x[3] for x in rows[2:])
    assert turns([(0, 1500, "A")], lambda *_: np.array([np.nan]), 0, 2000) == []


def test_wespeaker_centroid_uses_each_clean_turn_and_bounds(monkeypatch):
    from tools import track_compare as tc

    def extract(kind, path, samples, **kw):
        assert samples == [{"start_ms": 0, "end_ms": 800}, {"start_ms": 2000, "end_ms": 32000}]
        assert kw["voice_limit"] == 30000
        return [np.array([4.0, 0.0]), np.array([0.0, 3.0])], 0.7

    monkeypatch.setattr(tc, "_extract", extract)
    result, threshold = tc.representatives(
        "voice", "fixture", [{"spans": [[0, 800], [810, 1200], [2000, 37000]]}], wespeaker=True
    )
    np.testing.assert_allclose(result[0], np.full(2, 1 / np.sqrt(2)))
    assert threshold == 0.7


def test_speaker_reconciliation_requires_full_groups_consensus_and_disjoint_turns():
    from tools.track_compare import corroborate_speakers

    rows = [{"spans": [[i * 10, i * 10 + 10]]} for i in range(6)]
    a, b = np.eye(2)
    vectors = [a, a, a, a, b, b]
    primary = [[0, 1], [2, 3]]
    assert corroborate_speakers(rows, primary, vectors, [[0, 1, 2, 3]]) == [[0, 1, 2, 3]]
    assert corroborate_speakers(rows, primary, vectors, [[0, 1, 2]]) == primary
    assert corroborate_speakers(rows, primary, vectors, [[0, 1, 2, 3, 4]]) == primary
    rows[1]["spans"].append([30, 31])
    assert corroborate_speakers(rows, primary, vectors, [[0, 1, 2, 3]]) == primary
