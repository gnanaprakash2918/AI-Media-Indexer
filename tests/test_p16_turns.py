from indexer.media.turns import assign, diary


def test_duet():
    turns = [("A", 0, 2000), ("B", 1000, 2500), ("A", 4000, 5000)]
    assert assign((1050, 1100), turns)[0] is None
    assert assign((500, 1000), turns)[0] == "A"
    assert diary(turns, "A") == ([(0, 2000), (4000, 5000)], 3000)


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
    vectors = iter([np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.98, 0.02])])
    turns = cluster(spans, lambda a, b: next(vectors))
    out = unpack("voice", turns, 0, 8500)
    assert out[0]["key"] == out[2]["key"] != out[1]["key"]
    assert all(r["uncertain"] for r in out[3:])
    assert [r["overlap"] for r in out] == [False] * 3 + [True, True, False]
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
