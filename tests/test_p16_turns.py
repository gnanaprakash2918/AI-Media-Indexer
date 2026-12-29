from indexer.media.turns import assign, diary


def test_speaker_comparison_uses_multiple_turns_and_retains_every_exclusion(monkeypatch):
    import numpy as np

    from tools import track_compare

    # Five pieces of one voice. The longest turn in each has a different
    # distortion. Two more clean samples agree. The last voice is unrelated.
    rows, vectors = [], {}
    for i in range(6):
        at = i * 300000
        spans = [
            (at + j * 4000, at + j * 4000 + duration)
            for j, duration in enumerate((3200, 2700, 2100, 1500, 800))
        ]
        rows.append({"start_ms": at, "end_ms": at + 3200, "spans": spans})
        basis = np.eye(7)
        clean = basis[0 if i < 5 else 6]
        for j, (start, _) in enumerate(spans):
            vectors[start] = clean if j else 0.76 * clean + 0.65 * basis[i + 1]
    seen = []

    def extract(path, items):
        seen.extend(row["start_ms"] for row in items)
        return [vectors[row["start_ms"]] for row in items], 0.65

    monkeypatch.setattr(track_compare, "voices", extract)
    reps, threshold = track_compare.representatives("voice", "synthetic", rows)
    assert track_compare.clusters(rows, reps, threshold) == [[0, 1, 2, 3, 4]]
    assert len(seen) == 18
    assert all(t % 300000 < 12000 for t in seen)
    rows[4]["spans"].append((14000, 16400))
    rows[0]["spans"].append((15000, 16200))
    assert track_compare.clusters(rows, reps, threshold) == [[0, 1, 2, 3]]


def test_inconsistent_voice_samples_abstain(monkeypatch):
    import numpy as np

    from tools import track_compare

    rows = [{"start_ms": 0, "end_ms": 2000, "spans": [(0, 2000), (4000, 5500)]}]
    monkeypatch.setattr(track_compare, "voices", lambda *args: (list(np.eye(2)), 0.65))
    reps, _ = track_compare.representatives("voice", "synthetic", rows)
    assert reps == [None]


def test_duet():
    turns = [("A", 0, 2000), ("B", 1000, 2500), ("A", 4000, 5000)]
    assert assign((1050, 1100), turns)[0] is None
    assert assign((500, 1000), turns)[0] == "A"
    assert diary(turns, "A") == ([(0, 2000), (4000, 5000)], 3000)


def test_voice_sample_limit_does_not_cut_off_late_words_or_hide_interruptions():
    import numpy as np

    from indexer.worker.stages.tracks import unpack
    from tools.local_tracks import wespeaker_turns
    from tools.main_voices import turns

    spans = [(0, 48000, "A"), (35000, 35400, "B"), (48000, 48500, "B")]
    samples = []

    def encode(a, b):
        samples.append((a, b))
        return np.array([1.0, 0.0])

    for provider in (wespeaker_turns, lambda rows, enc: turns(rows, enc, 0, 50000)):
        samples.clear()
        intervals = provider(spans, encode)
        assert samples == [(0, 30000), (35400, 48000)]
        rows = unpack("voice", intervals, 0, 50000)
        assert [(r["start_ms"], r["end_ms"], r["overlap"]) for r in rows] == [
            (0, 35000, False),
            (35000, 35400, True),
            (35000, 35400, True),
            (35400, 48000, False),
            (48000, 48500, False),
        ]
        assert [r["uncertain"] for r in rows] == [False, True, True, False, True]
        assert rows[0]["key"] == rows[3]["key"]
        assert len({row["key"] for row in rows if row["uncertain"]}) == 3
        clean = [tuple(row[:3]) for row in intervals if not row[3]]
        assert assign((46400, 46800), clean)[0] == intervals[0][0]


def test_nested_and_adjacent_interruptions_do_not_duplicate_time_or_fill_gaps():
    from tools.voice_intervals import speech_intervals

    rows = speech_intervals(
        [(6, 10, "C"), (0, 20, "A"), (4, 5, "D"), (3, 6, "B"), (12, 14, "B"), (21, 22, "A")]
    )
    assert [row for row in rows if row[2] == "A"] == [
        (0, 3, "A", False),
        (3, 10, "A", True),
        (10, 12, "A", False),
        (12, 14, "A", True),
        (14, 20, "A", False),
        (21, 22, "A", False),
    ]
    assert all(overlap for _, _, speaker, overlap in rows if speaker != "A")


def test_diarization_split_and_abstention():
    import numpy as np

    from indexer.worker.stages.tracks import unpack
    from tools.local_tracks import cluster

    spans = [
        (0, 1500, "0"),
        (1600, 3000, "0"),
        (3200, 4600, "0"),
        (4700, 6500, "0"),
        (5900, 7400, "1"),
        (8000, 8300, "0"),
    ]
    vectors = iter(
        [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.98, 0.02]), np.array([1.0, 0.0])]
    )
    turns = cluster(spans, lambda a, b: next(vectors))
    out = unpack("voice", turns, 0, 8500)
    assert out[0]["key"] == out[2]["key"] != out[1]["key"]
    assert out[3]["key"] == out[0]["key"] and out[3]["end_ms"] == 5900
    assert all(r["uncertain"] for r in out[4:])
    assert [r["overlap"] for r in out] == [False] * 4 + [True, True, False, False]
    assert unpack("voice", [["0", 8500, 9900, False]], 8500, 10000)[0]["key"] != out[0]["key"]


def test_invalid_times_and_literal_quotes():
    import pytest

    from indexer.api.routes.tracks import track_query
    from indexer.worker.stages.tracks import unpack

    assert track_query('speaker 2 saying "hello"') == ("voice", 2, "hello")
    assert track_query('"Voice 1"') is None
    assert track_query("who is speaking") is None
    for a, b in [(100, 100), (101, 99), (-2, 50), (100, 1001)]:
        with pytest.raises(ValueError):
            unpack("voice", [["1", a, b, False]], 0, 1000)


def test_group_labels_are_scoped_and_unambiguous():
    from uuid import uuid4

    import pytest
    from pydantic import ValidationError

    from indexer.api.routes.track_labels import Edit
    from indexer.api.routes.tracks import track_query

    member = {"id": uuid4(), "revision": 0}
    assert track_query('speaker named "River"') == ("voice", "River", "")
    assert track_query("voices named नदी") == ("voice", "नदी", "")
    assert track_query("face named Atlas") == ("face", "Atlas", "")
    assert track_query('"voice named River"') is None
    assert track_query("object named Green apple") == ("mask", "Green apple", "")
    assert Edit(members=[member]).label is None
    for label in ("  ", "bad\nlabel", "a" * 65):
        with pytest.raises(ValidationError):
            Edit(members=[member], label=label)
    for members in ([], [member, member], [dict(member, revision=-1)]):
        with pytest.raises(ValidationError):
            Edit(members=members, label="River")


def test_long_speaker_evidence_is_bounded_and_keeps_selected_turn(monkeypatch):
    import numpy as np

    from tools import track_compare as tc

    row = {"start_ms": 0, "end_ms": 60000, "spans": [(0, 60000)], "anchor": [1000, 46000]}
    assert tc.speaker_windows(row) == [(1000, 11000), (18500, 28500), (36000, 46000)]
    assert tc.speaker_windows({"start_ms": 120, "end_ms": 15120}) == [
        (120, 5120),
        (5120, 10120),
        (10120, 15120),
    ]
    assert tc.speaker_windows({"start_ms": 0, "end_ms": 850}) == []
    seen = []

    def extract(path, items):
        seen.extend(items)
        return [
            np.array([0.0, 1.0]) if item["start_ms"] == 1000 else np.array([1.0, 0.0])
            for item in items
        ], 0.65

    monkeypatch.setattr(tc, "voices", extract)
    reps, _ = tc.representatives("voice", "synthetic", [row])
    np.testing.assert_allclose(reps[0], [1, 0])
    assert len(seen) == 3


def test_short_noisy_turn_does_not_erase_the_speaker_history():
    import numpy as np

    from tools.local_tracks import cluster

    angles = [0, 0, 0, 0, 0, 50, -40]
    spans = [(i * 3000, i * 3000 + 2000, "A") for i in range(len(angles))]

    def encode(a, b):
        t = np.deg2rad(angles[a // 3000])
        return np.array([np.cos(t), np.sin(t)])

    assert {turn[0] for turn in cluster(spans, encode)} == {"0"}


def test_drifting_centroid_cannot_bridge_contradictory_voices():
    import numpy as np

    from tools.local_tracks import cluster
    from tools.main_voices import turns

    spans = [(i * 2000, i * 2000 + 1500, "A") for i in range(4)]

    def encode(a, b):
        angle = np.deg2rad([0, 45, 75, 0][a // 2000])
        return np.array([np.cos(angle), np.sin(angle)])

    for rows in (cluster(spans, encode), turns(spans, encode, 0, 8000)):
        assert rows[0][0] == rows[1][0] == rows[3][0]
        assert rows[2][0].startswith("uncertain-")


def test_missing_speaker_embedding_keeps_an_unassigned_interval():
    import numpy as np

    from tools.main_voices import turns

    spans = [(0, 2000, "A"), (3000, 5000, "A")]
    rows = turns(spans, lambda a, b: None if a == 0 else np.array([np.nan]), 0, 5000)
    assert rows == [["uncertain-0", 0, 2000, False], ["uncertain-1", 3000, 5000, False]]


def test_returning_tracks_need_multiple_independent_links_and_no_collisions():
    import numpy as np

    from tools.track_compare import clusters

    def views(degrees):
        angles = np.deg2rad(degrees)
        return np.column_stack((np.cos(angles), np.sin(angles)))

    rows = [{"start_ms": i * 1000, "end_ms": i * 1000 + 800} for i in range(6)]
    # First and last views alone do not pass, but both match the middle two.
    vector = views([-28, -5, 5, 28, 140, 153])
    assert clusters(rows, vector, 0.65) == [[0, 1, 2, 3], [4, 5]]
    assert clusters(rows[:2], vector[[0, 3]], 0.65) == []
    rows[0]["spans"] = [(0, 800), (3000, 3100)]
    assert all(not {0, 3}.issubset(group) for group in clusters(rows, vector, 0.65))
    # A single chain through two people cannot satisfy the holdout check.
    assert all(len(g) < 4 for g in clusters(rows[:4], views([0, 32, 64, 96]), 0.65))
