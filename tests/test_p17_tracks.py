from indexer.media.tracking import Tracker


def test_objects_share_exact_visual_measurements_with_faces(monkeypatch):
    from tools import local_tracks

    def capture(path, start, end, **options):
        return options

    monkeypatch.setattr(local_tracks, "faces", capture)
    for kind in ("face", "object"):
        args = local_tracks.detect_window(kind, "movie", 0, 1000, [], [80, 880])
        assert args["indexed"] == [80, 880]
        assert args.get("objects", False) == (kind == "object")


def test_moving_object_keeps_track_only_while_measurements_support_motion():
    def box(x):
        return ("car", (x, 0.1, x + 0.2, 0.4))

    tracker = Tracker("car")
    birth = tracker.update(0, [box(0.10)])
    assert tracker.update(0.12, [box(0.19)]) == birth
    assert tracker.update(0.32, [box(0.34)]) == birth
    assert tracker.update(0.52, [box(0.49)], cut=True) != birth


def test_detection_covers_indexed_changes_without_moving_periodic_samples():
    from tools.local_tracks import detection_ticks

    def sample(times, start, end, anchors):
        frames = [(t, str(t)) for t in times]
        return [int(frame) for _, frame in detection_ticks(frames, start, end, anchors)]

    frames = list(range(0, 1200, 40))
    regular = sample(frames, 200, 1000, ())
    assert regular == [200, 400, 600, 800]
    # The only searchable images inside the appearance are between detector ticks.
    indexed = [200, 320, 560, 840]
    ticks = sample(frames, 200, 1000, indexed)
    assert ticks == sorted(set(regular + indexed))
    # A missing tick never moves to a neighboring frame, even with a sparse clock.
    assert sample([0, 160, 440, 520, 960], 0, 960, [40, 520]) == [0, 440, 520]


async def test_detector_anchors_are_current_scoped_and_windowed(search_catalog, monkeypatch):
    from indexer.db import tables as t
    from indexer.worker.stages import tracks

    db, user, scope, _, _, revisions = search_catalog
    monkeypatch.setattr(tracks, "image_space", lambda: "current")
    for revision, space, ticks in [
        (revisions[0], "current", [0, 160, 480, 880, 1000]),
        (revisions[0], "old", [240]),
        (revisions[1], "current", [320]),
    ]:
        await db.execute(
            t.frame_batches.insert().values(
                **scope,
                revision_id=revision,
                space=space,
                ordinal=0,
                times_ms=ticks,
                embeddings=bytes(3072 * len(ticks)),
            )
        )
    assert await tracks.visual_anchors(db, user, revisions[0], 160, 1000) == [160, 480, 880]
    assert await tracks.visual_anchors(db, user, revisions[0], 1000, 2000) == [1000]
    assert await tracks.visual_anchors(db, user, revisions[2], 0, 1000) == []


def test_batched_track_permissions_preserve_whole_record_requirements():
    from types import SimpleNamespace

    from indexer.policy.tracks import reviewed_purposes

    def review(key, purpose, **changes):
        values = {
            "revision_id": key,
            "purpose": purpose,
            "participant_id": None,
            "decision": "nonpersonal",
            "start_ms": 0,
            "end_ms": 1000,
            "epoch": 7,
        }
        return SimpleNamespace(**(values | changes))

    rows = [
        review(key, purpose)
        for key in range(8)
        for purpose in ("process", "search", "playback", "face")
    ]
    rows.extend(
        [
            review(1, "face", start_ms=1),
            review(2, "playback", end_ms=999),
            review(3, "voice", epoch=6, participant_id="p"),
            review(4, "voice", decision="denied"),
            review(5, "voice", epoch=6),
            review(0, "voice"),
            review(8, "face"),
        ]
    )
    permitted = reviewed_purposes(rows, {key: 1000 for key in range(6)} | {6: 1001}, 7)
    core = {"process", "search", "playback"}
    assert permitted == {0: core | {"face", "voice"}, 1: core, 5: core | {"face"}}
    assert not reviewed_purposes(rows, {key: 1000 for key in range(7)}, 8)


def test_cross_window_anchor_preserves_sample_order_and_bounds(monkeypatch):
    from tools import track_compare

    played = []

    def extract(path, samples):
        played.append(samples)
        return [s["start_ms"] for s in samples], 0.65

    monkeypatch.setattr(track_compare, "voices", extract)
    rows = [{"start_ms": start, "end_ms": start + 12000} for start in [3600000, 0, 13000, 300000]]
    vectors, threshold = track_compare.representatives("voice", "synthetic", rows)
    assert vectors == [3600000, 0, 13000, 300000]
    assert threshold == 0.65
    assert [len(batch) for batch in played] == [2, 1, 1]
    assert all(batch[-1]["end_ms"] - batch[0]["start_ms"] <= 23000 for batch in played)


def test_ambiguity():
    for rate in [30, 60, 120, 240]:
        tracker = Tracker("session")
        box = (0.1, 0.2, 0.3, 0.4)
        initial = tracker.update(0, [("case", box)])
        assert tracker.update(rate / rate / 10, [("case", box)]) == initial
        assert tracker.update(0.2, [("case", box), ("case", box)]) == [None, None]
        assert tracker.update(0.5, [("case", box)], cut=True) != initial


def test_fractional_first_detection_matches_index_tick_and_crop():
    from indexer.media.grouping import face_examples
    from indexer.worker.stages.tracks import face_spans

    boxes = [[[0.1, 0.2, 0.4, 0.7], 0.96]]
    # Same original frame, legacy rounded worker and current worker.
    for start in (417, 416):
        frame = [start, 500, 5, 1, 12, False, boxes]
        (row,) = face_spans([frame], 0, 1000)
        assert row["start_ms"] == 416
        assert row["detections"][0]["pts"] == 5
        assert face_examples([row])[0]["start_ms"] == 416
        assert face_examples([dict(row, start_ms=417)])[0]["start_ms"] == 416


def test_quarter_second_at_12_fps_does_not_split_two_stationary_faces():
    from indexer.worker.stages.tracks import face_spans

    boxes = [[[0.1, 0.2, 0.4, 0.7], 0.96], [[0.6, 0.2, 0.9, 0.7], 0.98]]
    # Each 200 ms target is mapped to the next available 12 fps source tick.
    ticks = [0, 3, 5, 8, 10, 12]
    frames = [
        [round(tick * 1000 / 12), round((tick + 1) * 1000 / 12), tick, 1, 12, False, boxes]
        for tick in ticks
    ]
    rows = face_spans(frames, 0, 1200)
    assert len(rows) == 2
    assert all([d["pts"] for d in r["detections"]] == ticks for r in rows)
    for origin in [0.417, 360000.417]:
        tracker = Tracker("gap")
        seen = [("face", boxes[0][0])]
        first = tracker.update(origin, seen)
        assert tracker.update(origin + 0.250, seen) == first
        assert tracker.update(origin + 0.501, seen) != first


def test_sampled_face_spans_preserve_gaps_cuts_and_ticks():
    from indexer.api.routes.tracks import track_query
    from indexer.worker.stages.tracks import face_spans

    def frame(ms, found=True, cut=False):
        boxes = [[[0.1, 0.1, 0.6, 0.6], 0.92]] if found else []
        return [ms, ms + 40, ms * 90, 1, 90000, cut, boxes]

    data = [frame(0), frame(200), frame(400, False), frame(600), frame(800, cut=True)]
    results = face_spans(data, 0, 1000)
    assert [(r["start_ms"], r["end_ms"]) for r in results] == [(0, 240), (600, 640), (800, 840)]
    assert results[0]["detections"][1]["pts"] == 18000
    assert results[0]["detections"][0]["box"]["tb"] == [1, 90000]
    assert track_query("faces") == ("face", None, "")
    assert track_query("face 1 saying hello") is None
    assert track_query("face with saying") == ("face", None, "saying")
    assert track_query("face 1 with hello") == ("face", 1, "hello")


def test_bad_detection_fails_closed():
    import pytest

    from indexer.worker.stages.tracks import face_spans

    for row in [[0, 40, 1, 1, 10, False, []], [0, 40, 0, 1, 10, False, [[[0, 0, 2, 2], 0.9]]]]:
        with pytest.raises(ValueError):
            face_spans([row], 0, 1200)


def test_suggestions_abstain_for_weak_or_invalid_vectors():
    import numpy as np

    from tools.track_compare import compare

    ref = np.array([[1, 0]])
    vectors = [
        ref,
        np.array([0.8, 0.6]),
        None,
        np.array([0, 1]),
        ref,
        np.zeros(2),
        np.array([np.nan, 0]),
    ]
    assert compare(vectors, 0.55) == [4, 1]
    assert compare([None, ref], 0.55) is None
    assert compare([np.zeros(2)], 0.55) is None


def test_displayed_detection_pixels_follow_phone_rotation():
    import numpy as np

    from tools.local_tracks import detector_image

    frame = np.arange(18).reshape(2, 3, 3)

    class Example:
        rotation = 90
        width = 3
        height = 2

        def reformat(self, **kwargs):
            return self

        def to_ndarray(self):
            return frame

    assert np.array_equal(detector_image(Example()), np.rot90(frame))


def test_cluster_review_rejects_simultaneous_faces_and_transitive_bridges():
    import numpy as np

    from tools.track_compare import clusters

    def angle(degrees):
        rad = np.deg2rad(degrees)
        return np.array([np.cos(rad), np.sin(rad)])

    rows = [{"start_ms": i * 1000, "end_ms": (i + 1) * 1000} for i in range(6)]
    vectors = [angle(0), angle(35), angle(70), angle(160), angle(158), None]
    assert clusters(rows, vectors, 0.65) == [[0, 1], [3, 4]]
    rows[4]["start_ms"] = 3800
    assert clusters(rows, vectors, 0.65) == [[0, 1]]
    assert clusters(rows, [None] * 6, 0.65) == []


def test_group_removal_requires_all_current_versions():
    from types import SimpleNamespace
    from uuid import uuid4

    import pytest
    from fastapi import HTTPException

    from indexer.api.routes.tracks import RemoveGroup, check_removal

    first = SimpleNamespace(id=uuid4(), revision=4)
    second = SimpleNamespace(id=uuid4(), revision=3)

    def request(*members):
        return RemoveGroup(
            group_id=first.id, decision="remove_indexed_group", members=[vars(m) for m in members]
        )

    rows = [first, second]
    assert set(check_removal(request(second, first), rows)) == {first.id, second.id}
    for body, actual, code in [
        (request(first, first), rows, 422),
        (request(first), rows, 409),
        (request(*rows), [], 404),
        (request(*rows), [first, SimpleNamespace(id=second.id, revision=4)], 409),
    ]:
        with pytest.raises(HTTPException) as error:
            check_removal(body, actual)
        assert error.value.status_code == code


def test_object_track_resets_on_cut_and_validates_labels():
    import pytest

    from indexer.api.routes.tracks import track_query
    from indexer.worker.stages.tracks import unpack

    boxes = [[[0.1, 0.1, 0.7, 0.8], 0.82, 2]]
    data = [
        [a, a + 40, a, 1, 1000, cut, boxes] for a, cut in [(0, True), (200, False), (400, True)]
    ]
    rows = unpack("object", data, 0, 500)
    assert [(r["label"], r["start_ms"], r["end_ms"]) for r in rows] == [
        ("car", 0, 240),
        ("car", 400, 440),
    ]
    assert len(rows[0]["detections"]) == 2
    assert rows[0]["detections"][0]["class"] == "car"
    assert track_query("detected objects with car") == ("object", "car", "")
    assert track_query("objects") == ("mask", None, "")
    boxes[0][2] = "arbitrary user name"
    with pytest.raises(ValueError):
        unpack("object", data, 0, 500)


def test_manual_cluster_membership_and_partial_clip_splits():
    from types import SimpleNamespace
    from uuid import uuid4

    import pytest
    from fastapi import HTTPException

    from indexer.api.routes.track_clusters import (
        Arrange,
        default_label,
        selection_parts,
        validate_selection,
    )

    first, second, third = uuid4(), uuid4(), uuid4()
    left, right, other = uuid4(), uuid4(), uuid4()
    tracks = [
        SimpleNamespace(
            id=first, revision=4, group_id=str(first), state="estimated", label="Voice cluster 1"
        ),
        SimpleNamespace(
            id=second, revision=1, group_id=str(second), state="estimated", label="River"
        ),
    ]
    edit = Arrange.model_validate(
        {
            "action": "move",
            "selection": [{"id": first, "revision": 4, "fragments": [left, right]}],
            "destination": second,
            "target": [{"id": second, "revision": 1}],
        }
    )
    validate_selection(edit, tracks, {first: {left, right, other}})
    assert default_label("voice", tracks) == "Voice cluster 2"
    member = edit.selection[0]
    assert selection_parts(member, {left, right, other}, False) == (False, [(left, right)])
    assert selection_parts(member, {left, right}, False) == (True, [])
    assert selection_parts(member, {left, right, other}, True) == (False, [(left,), (right,)])
    assert selection_parts(member, {left, right}, True) == (True, [(right,)])
    inverse = member.model_copy(update={"exclude": True})
    assert selection_parts(inverse, {left, right, other}, False) == (False, [(other,)])
    with pytest.raises(HTTPException) as error:
        validate_selection(
            edit.model_copy(update={"selection": (inverse,)}), tracks, {first: {left, right}}
        )
    assert error.value.status_code == 422
    # Missing, changed or uncertain tracks, wrong fragments and partial targets all fail closed.
    for rows, clips, status in [
        (tracks[:1], {first: {left, right}}, 404),
        (tracks, {first: {left, other}}, 409),
        ([*tracks, SimpleNamespace(id=third, group_id=str(second))], {first: {left, right}}, 409),
    ]:
        with pytest.raises(HTTPException) as error:
            validate_selection(edit, rows, clips)
        assert error.value.status_code == status
    tracks[1].revision += 1
    with pytest.raises(HTTPException) as error:
        validate_selection(edit, tracks, {first: {left, right}})
    assert error.value.status_code == 409
    tracks[0].state = "uncertain"
    with pytest.raises(HTTPException) as error:
        validate_selection(edit, tracks, {first: {left, right}})
    assert error.value.status_code == 404


def test_cluster_requests_reject_ambiguous_and_duplicate_selections():
    from uuid import uuid4

    import pytest
    from pydantic import ValidationError

    from indexer.api.routes.track_clusters import Arrange

    member = {"id": uuid4(), "revision": 1}
    fid = uuid4()
    for options in [
        {"selection": [member, member]},
        {"selection": [{**member, "fragments": [fid, fid]}]},
        {"selection": [{**member, "fragments": []}]},
        {"action": "move"},
        {"action": "move", "destination": uuid4(), "target": [member]},
        {"action": "detach", "label": "Bad"},
        {"label": "Voice 18"},
        {"label": "   "},
        {"label": "ab\ncd"},
    ]:
        with pytest.raises(ValidationError):
            Arrange.model_validate({"action": "create", "selection": [member]} | options)
    assert (
        Arrange.model_validate(
            {"action": "create", "selection": [member], "label": "  River  "}
        ).label
        == "River"
    )


def test_face_motion_can_carry_a_fast_turn_but_never_crosses_gaps_or_cuts():
    def face(x):
        return ("face", (x, 0.1, x + 0.20, 0.4))

    tracker = Tracker("motion")
    birth = tracker.update(0, [face(0.10)])
    assert tracker.update(0.20, [face(0.19)]) == birth
    # A shift of 65 percent of face width would fail a stationary IoU check.
    assert tracker.update(0.40, [face(0.32)]) == birth
    assert tracker.update(0.60, []) == []
    assert tracker.update(0.80, [face(0.45)]) != birth
    current = tracker.update(1.0, [face(0.5)])
    assert tracker.update(1.2, [face(0.55)], cut=True) != current
    tracker = Tracker("crossing")
    tracker.update(0, [face(0.1), face(0.5)])
    tracker.update(0.20, [face(0.18), face(0.42)])
    assert tracker.update(0.40, [face(0.30)]) == [None]


def test_landmarks_preserve_pixel_centres_in_oriented_source_frame():
    import numpy as np

    from tools.track_compare import detailed_landmarks

    original = np.array(
        [10, 20, 45, 50, 15, 23, 49, 23, 32, 35, 25, 49, 36, 49, 0.93], dtype=np.float32
    )
    saved = original.copy()
    detailed = detailed_landmarks(original, (640, 360, 3), (1920, 1080, 3))
    np.testing.assert_allclose(detailed[:4], [30, 60, 135, 150])
    np.testing.assert_allclose(detailed[4:6], [46, 70])
    assert original[-1] == detailed[-1]
    np.testing.assert_array_equal(saved, original)
    restored = detailed_landmarks(detailed, (1920, 1080, 3), (640, 360, 3))
    np.testing.assert_allclose(restored, original)
