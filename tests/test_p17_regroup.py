"""Existing automatic groups can be joined without touching human corrections."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from indexer.api.routes import auto_groups, track_labels, tracks
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.media import grouping
from indexer.worker.scheduler import enqueue
from indexer.worker.stages import tracks as worker
from tools.seed import identity, seed


@pytest.mark.parametrize("kind", ["face", "voice"])
def test_cross_recording_comparison_uses_separate_clocks_and_rejects_weak_matches(
    kind, monkeypatch
):
    import numpy as np

    from tools import track_compare

    paths = []

    def encode(channel, path, rows, **kwargs):
        paths.append(path)
        assert channel == kind
        assert all(row["start_ms"] == 500 for row in rows)
        return [np.array(v) for v in ([(1, 0)] if path == "a" else [(0, 1), (1, 0)])], 0.65

    monkeypatch.setattr(track_compare, "representatives", encode)
    rows = [
        {"path": path, "start_ms": 500, "end_ms": 2000, "spans": [[500, 2000]]}
        for path in ("a", "b", "b")
    ]
    assert track_compare.other_recordings(kind, rows) == [2]
    assert paths == ["a", "b"]


@pytest.mark.parametrize("kind", ["face", "voice"])
async def test_cross_recording_review_is_scoped_and_confirmation_keeps_local_groups(
    kind, search_catalog, tmp_path
):
    from datetime import UTC, datetime
    from io import BytesIO

    from fastapi import HTTPException

    from indexer.api.routes import name_matches as names
    from indexer.storage.local import Local

    db, user, scope, _, videos, revisions = search_catalog
    backend = Local(tmp_path)
    groups = []
    for revision, video in zip(revisions[:3], videos[:3], strict=True):
        media = scope | {"revision_id": revision}
        await db.execute(
            t.streams.insert().values(
                **media,
                ordinal=0,
                kind="video" if kind == "face" else "audio",
                codec="fixture",
                tb_num=1,
                tb_den=1000,
                details={},
            )
        )
        await db.execute(
            t.uploads.insert().values(
                **media,
                principal_id=user["principal_id"],
                name_display="generated",
                size=1,
                part_size=1,
                kind="media",
                language="und",
                state="complete",
                expires_at=datetime.now(UTC),
            )
        )
        await db.execute(
            t.reviews.insert().values(
                **media,
                start_ms=0,
                end_ms=4000,
                modality="all",
                purpose=kind,
                decision="nonpersonal",
                reviewer=user["principal_id"],
            )
        )
        path = backend.promote(backend.put_staged(BytesIO(b"sample")))
        size, version = backend.stat(path)
        await db.execute(
            t.renditions.insert().values(
                **media, object_ref=path, version=version, size=size, mime="video/mp4"
            )
        )
        job_id = await enqueue(db, scope, 0, kind, "fixture", revision)
        job = (
            (
                await db.execute(
                    t.jobs.update()
                    .where(t.jobs.c.id == job_id)
                    .values(state="committed")
                    .returning(t.jobs)
                )
            )
            .mappings()
            .one()
        )
        await worker.publish(
            db,
            job,
            [
                {
                    "key": str(i),
                    "start_ms": start,
                    "end_ms": start + 1400,
                    "uncertain": False,
                    "overlap": False,
                    "detections": [
                        {
                            "pts": start + 100,
                            "box": {"xyxy": [0.1, 0.2, 0.3, 0.4], "tb": [1, 1000]},
                            "class": "face",
                            "status": "observed",
                            "score": 0.98,
                        }
                    ],
                }
                for i, start in enumerate([200, 2000])
            ],
            groups=[["0", "1"]],
        )
        members = (
            await db.execute(
                tracks.published(user, revision, kind).add_columns(track_labels.group_id(user))
            )
        ).all()
        groups.append(
            {
                "video_id": video,
                "group_id": members[0].group_id,
                "members": [{"id": m.id, "revision": 1} for m in members],
            }
        )

    def review(entries):
        return names.NameReview(groups=entries, decision="reviewed_local_nonpersonal")

    body = review(groups)
    inputs = await names.samples(db, user, kind, body, backend)
    assert len(inputs) == 3 and len({sample["path"] for sample in inputs}) == 3
    assert all(len(sample["spans"]) == 2 for sample in inputs)
    assert "River" not in str(inputs)
    with pytest.raises(HTTPException, match="404"):
        await names.samples(db, user | {"principal_id": uuid4()}, kind, body, backend)
    with pytest.raises(HTTPException, match="409"):
        await names.samples(
            db,
            user,
            kind,
            review([groups[0], groups[1] | {"members": groups[1]["members"][:1]}]),
            backend,
        )

    async def save(selected, key):
        confirmation = names.NameConfirmation(**review(selected).model_dump(), label="River")
        return await names.confirm_name(kind, confirmation, key, user, db)

    key = uuid4()
    await save(groups[:2], key)
    await save(groups[:2], key)
    with pytest.raises(HTTPException, match="409"):
        await save(groups, key)
    for i, revision in enumerate(revisions[:3]):
        current = (
            await db.execute(
                tracks.published(user, revision, kind).add_columns(
                    track_labels.group_id(user), track_labels.revision(user)
                )
            )
        ).all()
        assert len(current) == 2
        assert all(
            row.group_id == groups[i]["group_id"]
            and row.revision == (2 if i < 2 else 1)
            and (row.label == "River") == (i < 2)
            for row in current
        )
    with pytest.raises(HTTPException, match="409"):
        await save([groups[2], groups[1]], uuid4())
    assert not await tracks.track_names(videos[2], kind, user, db)
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[2], t.reviews.c.purpose == kind)
        .values(decision="unavailable")
    )
    with pytest.raises(HTTPException, match="404"):
        await names.samples(db, user, kind, body, backend)


def test_edgeface_uses_rgb_mirrors_and_rejects_bad_pairs():
    import numpy as np

    from tools.edgeface import combine, prepare

    crop = np.zeros((112, 112, 3), dtype=np.uint8)
    crop[0, 0, 2] = 255
    inputs = prepare([crop])
    assert inputs.shape == (2, 3, 112, 112)
    assert inputs[0, :, 0, 0].tolist() == [1, -1, -1]
    np.testing.assert_array_equal(inputs[0], inputs[1, :, :, ::-1])
    x = np.zeros((6, 512), np.float32)
    x[0, 0], x[1, 1], x[2, 2] = 10, 1, 1
    x[4:, 4] = [np.nan, 1]
    valid, missing, invalid = combine(x, 3)
    np.testing.assert_allclose(valid[:2], [2**-0.5] * 2)
    assert missing is invalid is None
    with pytest.raises(ValueError):
        combine(x[:, :128], 3)


def test_rebuild_can_split_incorrect_automatic_faces_without_churning_good_ids():
    from indexer.api.routes.auto_groups import face_changes

    tracks = {i: {"group_id": name} for i, name in enumerate("aaabbcd")}
    assert face_changes(tracks, [[0, 1, 2], [3, 4]], set(tracks)) == []
    assert face_changes(tracks, [[0, 1], [3, 4], [5, 6]], set(tracks)) == [[0, 1], [5, 6], [2]]
    # An unmeasurable face freezes its entire old group. Do not infer absence.
    assert face_changes(tracks, [[0, 5], [3, 4]], {0, 1, 3, 4, 5, 6}) == []
    assert face_changes(tracks, [], set()) == []


@pytest.mark.parametrize("kind", ["face", "voice"])
async def test_reconsider_five_automatic_groups_with_revision_history(kind, monkeypatch):
    await seed()
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    owner = dict(scope, principal_id=uuid4(), epoch=1)
    video, revision = uuid4(), uuid4()
    source = SimpleNamespace(id=revision)

    async def allowed(*args):
        return True

    monkeypatch.setattr(worker, "permitted", allowed)
    async with engine.connect() as db:
        await db.execute(
            t.sources.insert().values(
                **scope, id=video, title="Synthetic", kind="video", state="published"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **scope,
                id=revision,
                video_id=video,
                version=1,
                object_ref=str(revision),
                object_version="1",
                size=1,
                content_digest="0" * 64,
                duration_ms=50000,
            )
        )
        job_id = await enqueue(db, scope, owner["epoch"], kind, "test", revision)
        job = (
            (
                await db.execute(
                    t.jobs.update()
                    .where(t.jobs.c.id == job_id)
                    .values(state="committed")
                    .returning(t.jobs)
                )
            )
            .mappings()
            .one()
        )
        rows = []
        for i in range(14):
            a = i * 3000
            rows.append(
                {
                    "key": str(i),
                    "start_ms": a,
                    "end_ms": a + 2200,
                    "overlap": False,
                    "uncertain": i == 13,
                    "detections": [
                        {
                            "pts": a + j,
                            "box": {"xyxy": [0.1, 0.2, 0.3, 0.4], "tb": [1, 1000]},
                            "class": "face",
                            "status": "observed",
                            "score": 0.98,
                        }
                        for j in [0, 400, 800, 1200]
                    ],
                }
            )
        await worker.publish(db, job, rows, groups=[[str(i), str(i + 1)] for i in range(0, 10, 2)])
        authorized = tracks.published(owner, revision, kind)
        saved = (await db.execute(authorized.add_columns(t.tracks.c.birth_key))).all()
        by_key = {row.birth_key: row.id for row in saved}
        for i, name in [(10, "Protected"), (11, None)]:
            await track_labels.apply(
                db,
                owner,
                authorized,
                kind,
                track_labels.Edit(members=[{"id": by_key[str(i)], "revision": 0}], label=name),
                uuid4(),
            )
        before, evidence = await auto_groups.snapshot(db, owner, source, kind)
        keys, samples = grouping.samples(kind, evidence)
        assert len(before) == 11
        if kind == "face":
            assert len(keys) == 11
            if grouping.face_method() == "face_query_decompose":
                assert all(type(row["prior"]) is int for row in samples)
                assert len({row["prior"] for row in samples}) == 6
            assert all(len(row["examples"]) == 3 and len(row["spans"]) == 1 for row in samples)
            merged = auto_groups.face_changes(
                before, [[by_key[str(i)] for i in range(10)]], set(keys)
            )
        else:
            assert len(keys) == 6
            assert sorted(len(row["spans"]) for row in samples) == [1, 2, 2, 2, 2, 2]
            pairs = [key for key, row in zip(keys, samples, strict=True) if len(row["spans"]) == 2]
            merged = auto_groups.expand(before, [pairs])
        assert len(merged) == 1 and set(merged[0]) == {by_key[str(i)] for i in range(10)}
        await grouping.persist(db, owner, before, merged)
        after, evidence = await auto_groups.snapshot(db, owner, source, kind)
        assert set(before) == set(after)
        assert not auto_groups.unchanged(before, after)
        assert len(grouping.samples(kind, evidence)[0]) == (11 if kind == "face" else 2)
        for key in merged[0]:
            current = after[key]
            assert current["revision"] == 2
            correction = (
                await db.execute(
                    select(t.corrections).where(t.corrections.c.id == current["parent"])
                )
            ).one()
            assert correction.supersedes == before[key]["parent"]
            assert correction.patch["original"] == before[key]["label"]
        # A new name between inference and commit excludes the complete group.
        await track_labels.apply(
            db,
            owner,
            authorized,
            kind,
            track_labels.Edit(
                members=[{"id": key, "revision": 2} for key in merged[0]], label="Reviewed"
            ),
            uuid4(),
        )
        latest, _ = await auto_groups.snapshot(db, owner, source, kind)
        assert set(latest) == {by_key["12"]}
        assert not auto_groups.unchanged(after, latest)
        # A group cover is a choice of clip. It must not rename the group or
        # mutate clustering, and it must disappear when its evidence is erased.
        from fastapi import HTTPException

        monkeypatch.setattr(tracks, "permitted", allowed)
        monkeypatch.setattr(
            tracks,
            "recordings",
            lambda *_: (
                select(t.revisions.c.id)
                .join(t.sources, t.sources.c.id == t.revisions.c.video_id)
                .where(t.revisions.c.id == revision)
            ),
        )
        target = by_key["3"]
        group = await db.scalar(
            select(track_labels.group_id(owner))
            .select_from(t.tracks)
            .where(t.tracks.c.id == target)
        )
        fragment = await db.scalar(select(t.fragments.c.id).where(t.fragments.c.track_id == target))
        body = tracks.PreviewChoice(track_id=target, group_id=group, fragment_id=fragment)
        key = uuid4()
        for _ in range(2):
            await tracks.choose_preview(video, kind, body, key, owner, db)
        assert await tracks.preview_choices(db, owner, authorized) == {target: fragment}
        sample = await tracks.cluster_samples(video, kind, tracks.Samples(ids=[target]), owner, db)
        assert sample[str(target)]["start_ms"] in range(9000, 10201)
        with pytest.raises(HTTPException):
            await tracks.choose_preview(
                video, kind, body.model_copy(update={"group_id": uuid4()}), uuid4(), owner, db
            )
        with pytest.raises(HTTPException):
            await tracks.choose_preview(
                video, kind, body.model_copy(update={"track_id": by_key["5"]}), uuid4(), owner, db
            )
        await tracks.choose_preview(
            video, kind, body.model_copy(update={"reset": True}), uuid4(), owner, db
        )
        assert await tracks.preview_choices(db, owner, authorized) == {}
        await tracks.choose_preview(video, kind, body, uuid4(), owner, db)
        assert (
            await db.scalar(
                select(track_labels.revision(owner))
                .select_from(t.tracks)
                .where(t.tracks.c.id == target)
            )
            == 3
        )
        # A segment deletion must not remove another member or its other turns.
        second = uuid4()
        result = (
            (await db.execute(select(t.fragments).where(t.fragments.c.id == fragment)))
            .mappings()
            .one()
        )
        await db.execute(
            t.fragments.insert().values(
                **{**result, "id": second, "start_ms": 46000, "end_ms": 47000}
            )
        )
        single = tracks.RemoveMember(
            member={"id": target, "revision": 3},
            fragment_id=fragment,
            decision="remove_indexed_member",
        )
        await tracks.remove_member(video, kind, single, owner, db)
        with pytest.raises(HTTPException) as stale:
            await tracks.remove_member(video, kind, single, owner, db)
        assert stale.value.status_code == 409
        assert (
            await db.scalar(select(t.fragments.c.track_id).where(t.fragments.c.id == second))
            == target
        )
        assert not await db.scalar(select(t.fragments.c.id).where(t.fragments.c.id == fragment))
        assert (
            await db.scalar(select(t.tracks.c.label).where(t.tracks.c.id == target)) == "Reviewed"
        )
        await worker.erase(db, owner, revision, kind, selected=[target])
        assert not await db.scalar(
            select(t.corrections.c.id).where(t.corrections.c.target_ref == fragment)
        )
        await db.rollback()


def test_long_appearance_keeps_distinct_views_for_changes_in_pose():
    detections = [
        {
            "pts": i * 250,
            "score": 0.99 - i * 0.01,
            "box": {"tb": [1, 1000], "xyxy": [0.2, 0.2, 0.5, 0.6]},
        }
        for i in range(20)
    ]
    examples = grouping.face_examples([{"start_ms": 0, "end_ms": 5000, "detections": detections}])
    assert [e["start_ms"] for e in examples] == [0, 1000, 2000, 3000, 4000]


def test_first_index_reconciles_distinct_views_only_with_three_model_support(monkeypatch):
    import numpy as np

    from tools import query_faces as q
    from tools import track_compare as tc

    rows = [{"spans": [(i * 200, i * 200 + 80)]} for i in range(9)]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    basis = np.eye(11)
    bank = [0.6 * basis[0] + 0.8 * basis[i + 1] for i in range(8)] + [basis[-1]]
    samples = [(v, v, v) for v in bank]
    monkeypatch.setattr(
        tc, "group_observations", lambda *a, **kw: {"groups": groups, "usable": list(range(9))}
    )

    def run():
        return q.fuse(rows, list(range(9)), samples, ingest=True)["groups"]

    assert run() == [list(range(8))]
    rows[4]["spans"] = rows[0]["spans"]
    assert run() == groups
    rows[4]["spans"] = [(800, 880)]
    for i in groups[1]:
        samples[i] = (bank[i], bank[i], 0.6 * basis[9] + 0.8 * basis[i + 1])
    assert run() == groups


def test_adjusted_lighting_cannot_overrule_a_conflicting_arcface_measurement():
    import numpy as np

    from tools import query_faces as q
    from tools.edgeface import LightingPair

    x, y = np.eye(2)
    rows = [{"spans": [(i * 100, i * 100 + 50)]} for i in range(6)]
    groups = [[0, 1, 2], [3, 4, 5]]
    vectors = [x] * 3 + [y] * 3
    samples = [(v, x, LightingPair(v, x)) for v in vectors]
    assert q.regroup_profiles(rows, groups, [], range(6), samples, vectors) == groups


def test_face_evidence_covers_each_part_of_an_appearance():
    # The three best detector scores are side by side at the beginning.
    detections = [
        {
            "pts": i * 200,
            "score": 0.99 - i * 0.01,
            "box": {"xyxy": [0.2, 0.3, 0.4, 0.5], "tb": [1, 1000]},
        }
        for i in range(12)
    ]
    examples = grouping.face_examples(
        [
            {
                "start_ms": 0,
                "end_ms": 2400,
                "detections": detections,
            }
        ]
    )
    assert [e["start_ms"] for e in examples] == [0, 800, 1600]


@pytest.mark.parametrize("threshold", [0.55, 0.65])
def test_weaker_matches_need_review_and_simultaneous_evidence_is_excluded(threshold):
    import numpy as np

    from tools.track_compare import matches

    x = threshold - 0.05
    vectors = [np.array([1, 0]), np.array([x, (1 - x * x) ** 0.5])]
    rows = [{"spans": [(0, 2000), (8000, 10000)]}, {"spans": [(3000, 5000)]}]
    assert matches(rows, vectors, threshold, "automatic") == []
    assert matches(rows, vectors, threshold, "clusters") == [[0, 1]]
    assert matches(rows, vectors, threshold, "anchor") == [1]
    rows[1]["spans"].append((9000, 11000))
    for mode in ("automatic", "clusters", "anchor"):
        assert matches(rows, vectors, threshold, mode) == []


def test_voice_anchor_is_the_exact_clip_and_review_respects_selected_window():
    from indexer.api.routes.track_compare import review_inputs

    inputs = [
        SimpleNamespace(group_id="a", start_ms=5000, end_ms=7200),
        SimpleNamespace(group_id="b", start_ms=15000, end_ms=18200),
    ]
    evidence = [
        {
            "key": key,
            "fragment": start,
            "start_ms": start,
            "end_ms": end,
            "overlap": False,
            "uncertain": False,
        }
        for key, start, end in [
            ("a", 0, 4900),
            ("a", 5000, 7200),
            ("b", 15000, 18200),
            ("b", 301000, 309000),
        ]
    ]
    _, values = review_inputs("voice", inputs, evidence, 5000, None)
    assert values[0]["anchor"] == [5000, 7200]
    assert values[0]["spans"] == [(0, 4900), (5000, 7200)]
    assert values[1]["start_ms"] == 301000
    _, values = review_inputs("voice", inputs, evidence, None, 0)
    assert values[1]["spans"] == [(15000, 18200)]
    assert values[1]["start_ms"] == 15000


def test_whole_group_size_limit_never_admits_partial_groups():
    tracks = {i: {"group_id": i // 501} for i in range(1001)}
    assert auto_groups.expand(tracks, [[0, 1]]) == []
    tracks.pop(1000)
    assert len(auto_groups.expand(tracks, [[0, 1]])[0]) == 1000


def test_large_automatic_group_uses_temporally_diverse_measured_faces():
    box = {"xyxy": [0.1, 0.2, 0.4, 0.6], "tb": [1, 1000]}
    rows = [
        {
            "start_ms": i * 1000,
            "end_ms": i * 1000 + 750,
            "detections": [{"pts": i * 1000, "box": box, "score": 0.99 - 0.01 * i}],
        }
        for i in range(10)
    ]
    # The first five have the highest scores. Later lighting and pose
    # changes still need a chance to contribute.
    examples = grouping.face_examples(list(reversed(rows)))
    assert [row["start_ms"] for row in examples] == [0, 2000, 4000, 6000, 8000]


def test_multi_view_consensus_does_not_join_competing_identities(monkeypatch):
    import numpy as np

    from tools import track_compare as tc

    a, b, c = np.eye(3)
    assert tc.consensus([a, a, a, b, b], 0.4) is None
    assert tc.consensus([a, a, b, b], 0.4) is None
    assert tc.consensus([a, b, (a + b)], 0.4) is None
    np.testing.assert_allclose(tc.consensus([a, a, a, b, c], 0.4), a)
    # Disagreement in the first three samples alone would lose this group.
    inputs = [{"examples": [{"start_ms": i * 1000, "end_ms": i * 1000 + 1} for i in range(5)]}]

    def read(kind, path, samples):
        assert len(samples) == 5
        return [a, b, c, a, a], 0.55

    monkeypatch.setattr(tc, "_extract", read)
    reps, threshold = tc.representatives("face", "synthetic", inputs)
    assert threshold == 0.55
    np.testing.assert_allclose(reps[0], a)


def test_view_change_keeps_distractors_and_concurrent_faces_separate():
    import numpy as np

    from tools.track_compare import clusters

    angles = np.deg2rad([-32, -3, 4, 34, 124, 137, 146])
    vectors = np.column_stack([np.cos(angles), np.sin(angles)])
    rows = [{"start_ms": i * 500, "end_ms": i * 500 + 300} for i in range(len(vectors))]
    rng = np.random.default_rng(97)
    for _ in range(50):
        order = rng.permutation(len(rows))
        result = clusters(rows, vectors[order], 0.55)
        assert {frozenset(order[g]) for g in result} == {frozenset(range(4)), frozenset((4, 5, 6))}
    assert clusters(rows[:2], vectors[[0, 3]], 0.55) == []
    rows[3]["spans"] = [(50, 200), (1500, 1800)]
    assert all(not {0, 3}.issubset(g) for g in clusters(rows, vectors, 0.55))


def test_separate_view_pairs_can_support_a_near_miss_but_one_view_cannot(monkeypatch):
    import numpy as np

    from tools import track_compare as tc

    # Each appearance contains two different poses. The corresponding pairs
    # agree more strongly than the two averaged embeddings.
    x, y, pose = np.eye(3, dtype=np.float32)
    other = 0.5 * x + np.sqrt(0.75) * y
    measurements = [
        np.sqrt(0.72) * mean + sign * np.sqrt(0.28) * pose
        for mean in (x, other)
        for sign in (-1, 1)
    ]
    rows = [
        {
            "start_ms": a,
            "end_ms": a + 800,
            "examples": [{"start_ms": at, "end_ms": at + 1} for at in (a, a + 600)],
        }
        for a in (0, 1000)
    ]
    monkeypatch.setattr(tc, "_extract", lambda *args: (measurements, 0.55))
    gallery = []
    vectors, threshold = tc.representatives("face", "synthetic", rows, views=gallery)
    assert tc.matches(rows, vectors, threshold, "automatic") == []
    assert tc.matches(rows, vectors, threshold, "automatic", views=gallery) == [[0, 1]]
    assert tc.view_score(0.50, gallery[0], gallery[1][:1], 0.55) == 0.50
    conflicting = gallery[1].copy()
    conflicting[1] = -conflicting[0]
    assert tc.view_score(0.50, gallery[0], conflicting, 0.55) == 0.50
    assert tc.view_score(0.32, gallery[0], gallery[1], 0.55) == 0.32
    rows[1]["spans"] = [(400, 1500)]
    assert tc.matches(rows, vectors, threshold, "automatic", views=gallery) == []


def test_face_report_rejects_unknown_model_and_bad_measurements():
    data = {"model": "EdgeFace Base", "usable": [0, 1], "groups": [[0, 1]]}
    keys = ["a", "b"]
    assert grouping.face_report(data, keys) == ([[0, 1]], set(keys), "EdgeFace Base")
    for change in (
        {"model": "unregistered"},
        {"usable": [0, 0]},
        {"usable": [False]},
        {"usable": [2]},
    ):
        with pytest.raises(ValueError):
            grouping.face_report({**data, **change}, keys)


def test_edgeface_reconciliation_requires_independent_agreement_and_no_overlap():
    import numpy as np

    from tools.track_compare import _coherent_rivals, _supported

    means = np.tile([1.0, 0.0], (4, 1))
    intervals = [[(i * 100, i * 100 + 80)] for i in range(4)]
    scores = np.array([-2.0, -2.0, 0.70, 0.69])
    assert _coherent_rivals(0, 1, 0.72, scores, means, intervals)
    intervals[-1] = [(210, 230)]
    assert not _coherent_rivals(0, 1, 0.72, scores, means, intervals)
    intervals[-1] = [(310, 330)]
    means[-1] = [0, 1]
    assert not _coherent_rivals(0, 1, 0.72, scores, means, intervals)
    assert not _supported([0], [1], means, 0.54, edge=True)
    assert not _supported([0], [1, 3], means, 0.54, edge=True)
    assert _supported([0], [1, 2], means, 0.54, edge=True)


def test_edgeface_gpu_retry_keeps_embedding_space(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from tools.edgeface import EdgeFace

    def fail(*args):
        raise RuntimeError("Synthetic GPU failure")

    gpu = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="x")],
        get_providers=lambda: ["CUDAExecutionProvider"],
        run=fail,
    )
    cpu = SimpleNamespace(run=lambda *_: [np.eye(2, 512, dtype=np.float32)])
    model = EdgeFace.__new__(EdgeFace)
    model.session = gpu
    monkeypatch.setattr(
        model, "_load", lambda providers: cpu if providers == ["CPUExecutionProvider"] else None
    )
    result = model.embed([np.zeros((112, 112, 3), dtype=np.uint8)])
    assert model.session is cpu
    assert len(result) == 1 and result[0].shape == (512,)
    assert np.isclose(np.linalg.norm(result[0]), 1)


def test_main_density_clustering_joins_27_connected_appearances_and_excludes_noise():
    import numpy as np

    from tools.main_faces import bounded_labels, from_labels

    angles = np.linspace(0, 1.8, 27)
    vectors = np.column_stack((np.cos(angles), np.sin(angles)))
    data = np.vstack((vectors, [[-1.0, 0.0], [-1.0, 0.0]]))
    labels = bounded_labels(data, batch=4)
    assert labels.tolist() == [0] * 27 + [-1, -1]
    rows = [{"spans": [(i * 100, i * 100 + 80)]} for i in range(len(data))]
    groups, trusted = from_labels(rows, list(range(len(data))), labels)
    assert groups == [list(range(27))]
    assert trusted == set(range(27))
    rows[26]["spans"].append((2700, 2800))
    rows[0]["spans"].append((2700, 2800))
    assert from_labels(rows, list(range(len(data))), labels) == ([], set())


def test_main_grouping_counts_distinct_observations_and_protects_ambiguous_tracks():
    from tools.main_faces import from_labels

    rows = [{"spans": [(i * 100, i * 100 + 80)]} for i in range(4)]
    # Three measurements across two non-overlapping clips form a valid core.
    assert from_labels(rows, [0, 0, 1, 2, 3], [0, 0, 0, -1, -1]) == ([[0, 1]], {0, 1})
    # A track shared by two different clusters must not join them.
    groups, usable = from_labels(rows, [0, 0, 1, 1, 2, 3], [0, 0, 0, 1, 1, 1])
    assert groups == [[2, 3]]
    assert usable == {2, 3}


def test_main_sface_encoding_is_a_single_normalized_descriptor():
    import numpy as np

    from tools.main_faces import encode

    feature = np.zeros((1, 128), dtype=np.float32)
    feature[0, :2] = [3, 4]
    calls = []

    def run(image):
        calls.append(image)
        return feature

    crop = object()
    result = encode(SimpleNamespace(feature=run), crop)
    assert calls == [crop]
    assert result.dtype == np.float64
    np.testing.assert_allclose(result[:2], [0.6, 0.8])
    assert np.isclose(np.linalg.norm(result), 1)
    feature.fill(0)
    assert encode(SimpleNamespace(feature=run), crop) is None


def test_second_pass_reunites_27_appearances_but_not_the_other_face(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(
        main_faces, "cluster_faces", lambda xs: main_faces.bounded_labels(np.stack(xs))
    )
    # Nine SFace islands from the same subject plus a different subject.
    basis = np.eye(10)
    rows = [{"spans": [(i * 100, i * 100 + 80)]} for i in range(30)]
    pairs = [(basis[i // 3], basis[0] if i < 27 else basis[1]) for i in range(30)]
    base = tc.group_observations(rows, range(30), pairs, use_edge=False)
    assert base["primary"] == len(base["groups"]) == 10
    result = tc.group_observations(rows, range(30), pairs, use_edge=True)
    assert result["primary"] == 10
    assert result["groups"] == [list(range(27)), [27, 28, 29]]
    rows[1]["spans"].append((3200, 3300))
    rows[10]["spans"].append((3200, 3300))
    result = tc.group_observations(rows, range(30), pairs, use_edge=True)
    assert all(not {1, 10}.issubset(group) for group in result["groups"])


def test_json_spans_allow_extra_matches_into_dbscan_groups_but_block_collisions(monkeypatch):
    import json

    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(
        main_faces, "cluster_faces", lambda xs: main_faces.bounded_labels(np.stack(xs))
    )
    # The inference subprocess receives arrays over stdin, even for tuple intervals.
    rows = [{"spans": [(i * 100, i * 100 + 100)]} for i in range(6)]
    rows[4]["spans"].append((800, 900))
    rows[5]["spans"].append((899, 920))
    payload = json.loads(json.dumps(rows))
    a, b, c, d = np.eye(4)
    pairs = [(a, a)] * 3 + [(b, a), (c, a), (d, a)]
    result = tc.group_observations(payload, range(6), pairs, use_edge=True)
    assert result["primary"] == 1
    assert result["groups"] == [[0, 1, 2, 3, 4]]
    assert tc.group_observations(payload, range(6), pairs, use_edge=False)["groups"] == [[0, 1, 2]]


def test_both_encoders_must_support_an_isolated_pair(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda xs: [-1] * len(xs))
    a, b = np.eye(2)
    rows = [{"spans": [(0, 10)]}, {"spans": [(10, 20)]}]

    def match(sface, edge):
        return tc.group_observations(rows, [0, 1], [(a, a), (sface, edge)], use_edge=True)["groups"]

    assert match(a, a) == [[0, 1]]
    assert match(a, b) == []
    assert match(b, a) == []


def test_duplicate_face_samples_do_not_count_toward_main_density(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    a = np.ones(128) / np.sqrt(128)
    monkeypatch.setattr(
        main_faces, "cluster_faces", lambda xs: main_faces.bounded_labels(np.stack(xs))
    )
    monkeypatch.setattr(tc, "edge_model", lambda: pytest.fail("main-only loaded EdgeFace"))

    def extract(kind, path, samples, *, extractor):
        assert [s["start_ms"] for s in samples] == [0, 200]
        return [(a, None)] * len(samples), None

    monkeypatch.setattr(tc, "_extract", extract)
    rows = [{"spans": [(i, i + 50)], "examples": [{"start_ms": i}] * 3} for i in (0, 200)]
    result = tc.automatic_faces("disposable", rows, main_only=True)
    assert result["groups"] == []
    assert result["compared"] == 2 and result["usable"] == []


def test_face_proposals_keep_only_track_quality_detections():
    import numpy as np

    from tools.local_tracks import track_candidates

    detections = np.zeros((2, 15))
    detections[:, -1] = [0.62, 0.94]
    det = SimpleNamespace(detect=lambda image: (0, detections))
    assert track_candidates(det, None)[:, -1].tolist() == [0.94]
    detections[:, -1] = 0.7
    assert track_candidates(det, None) is None


def test_main_seed_reunites_27_tracks_the_old_edge_only_pass_left_apart(monkeypatch):
    import numpy as np

    from tools import main_faces, track_compare

    monkeypatch.setattr(
        main_faces, "cluster_faces", lambda xs: main_faces.bounded_labels(np.stack(xs))
    )
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(27)]
    # Distinct weak EdgeFace views. No two clear the old seed cutoff.
    axes = np.eye(28)
    edge = np.sqrt(0.42) * axes[0] + np.sqrt(0.58) * axes[1:]
    assert track_compare.clusters(rows, edge, 0.54, edge=True) == []
    # Each SFace observation has close neighbors in adjacent poses.
    angles = np.linspace(0, 1.8, len(rows))
    sface = np.column_stack((np.cos(angles), np.sin(angles)))
    result = track_compare.group_observations(
        rows, range(27), list(zip(sface, edge, strict=True)), use_edge=True
    )
    assert result["groups"] == [list(range(27))]
    previous = {i: {"group_id": str(i)} for i in range(27)}
    assert auto_groups.face_changes(previous, result["groups"], set(result["usable"])) == [
        list(range(27))
    ]


def test_extra_face_in_hd_pass_does_not_replace_or_duplicate_existing_subject(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from tools import local_tracks as lt

    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[:50] = 128
    large = np.zeros((900, 1600, 3), dtype=np.uint8)
    main = np.array(
        [30, 60, 80, 100, 50, 80, 90, 80, 70, 100, 50, 120, 80, 120, 0.92], dtype=np.float32
    )
    duplicate = lt.detailed_landmarks(main, image.shape, large.shape)
    duplicate[0] += 4
    other = np.array(
        [950, 200, 32, 45, 958, 216, 972, 216, 964, 224, 959, 235, 971, 235, 0.89], dtype=np.float32
    )
    weak = other.copy()
    weak[0] = 1200
    weak[-1] = 0.67
    frame = SimpleNamespace(width=1920, height=1080)
    monkeypatch.setattr(lt, "detector_image", lambda *a, **k: large)
    monkeypatch.setattr(lt, "detect_faces", lambda *a: main[None])
    rejected = []
    monkeypatch.setattr(lt, "_confirm_subject", lambda image, detector, face: rejected.append(face))
    detector = SimpleNamespace(
        setInputSize=lambda shape: None,
        detect=lambda im: (None, np.stack([duplicate, other, weak])),
    )
    measured, found = lt.frame_faces(frame, image, detector)
    assert measured is large and len(found) == 2 and len(rejected) == 1
    np.testing.assert_allclose(lt.detailed_landmarks(found[0], large.shape, image.shape), main)
    np.testing.assert_allclose(found[1], other)
    # No unnecessary work for a stationary scene or a failed confirmation.
    assert lt.frame_faces(frame, image, detector, probe=False)[0] is image
    detector.detect = lambda im: (None, np.stack([duplicate, weak]))
    assert lt.frame_faces(frame, image, detector)[0] is image


def test_established_face_group_needs_two_encoders_and_disjoint_measured_times():
    import numpy as np

    from tools.track_compare import attach_supported_faces

    a, b, c = np.eye(3)
    rows = [{"spans": [[i * 100, i * 100 + 90]]} for i in range(6)]
    # One off-angle sighting falls below EdgeFace's ordinary joining threshold.
    angled = 0.46 * a + np.sqrt(1 - 0.46**2) * b
    aligned = 0.64 * a + np.sqrt(1 - 0.64**2) * b
    groups = [[0, 1, 2], [4, 5]]
    left = [a, a, a, angled, c, c]
    right = [a, a, a, aligned, c, c]
    assert attach_supported_faces(rows, groups, left, right) == [[0, 1, 2, 3], [4, 5]]
    assert groups == [[0, 1, 2], [4, 5]]
    # Agreement in EdgeFace alone, or a similarly convincing competing group,
    # is insufficient evidence for automatic assignment.
    assert attach_supported_faces(rows, groups, left, [a, a, a, c, c, c]) == groups
    assert attach_supported_faces(rows, groups, [a, a, a, angled, a, a], right) == groups
    rows[3]["spans"].append((51, 80))
    assert attach_supported_faces(rows, groups, left, right) == groups


def test_new_face_assignments_cannot_recruit_or_hide_simultaneous_competitors():
    import numpy as np

    from tools.track_compare import attach_supported_faces

    a, b, c = np.eye(3)
    rows = [{"spans": [[i * 100, i * 100 + 90]]} for i in range(6)]
    rows[4]["spans"] = [[340, 410]]
    first = 0.5 * a + np.sqrt(0.75) * b
    second = 0.48 * a + np.sqrt(1 - 0.48**2) * b
    # This candidate is similar to the new additions alone.
    bridge = 0.2 * a + 0.8 * b + np.sqrt(0.32) * c
    signals = [a, a, a, first, second, bridge]
    assert attach_supported_faces(rows, [[0, 1, 2]], signals, signals) == [[0, 1, 2, 3]]
    assert attach_supported_faces(rows, [[0, 1]], signals, signals) == [[0, 1]]


def test_recovery_only_accepts_one_centered_measurement(monkeypatch):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from tools.track_compare import recover_crop

    image = np.zeros((200, 320, 3), dtype=np.uint8)
    patch = np.zeros((224, 224, 3), dtype=np.uint8)
    cv = SimpleNamespace(BORDER_REPLICATE=0, warpAffine=lambda *_args, **_kwargs: patch)
    monkeypatch.setitem(sys.modules, "cv2", cv)
    good = np.array([48, 48, 128, 128] + [0] * 10 + [0.91])
    aligned = object()
    model = SimpleNamespace(alignCrop=lambda p, f: aligned)

    def check(found, box=(0.25, 0.1, 0.75, 0.9)):
        detector = SimpleNamespace(
            setInputSize=lambda shape: None, detect=lambda patch: (None, found)
        )
        return recover_crop(image, box, detector, model)

    assert check(good[None]) is aligned
    assert check(np.stack([good, good])) is None
    assert check(None) is None
    assert check(good[None], (0.25, 0.1, 0.26, 0.12)) is None
    for idx, value in [(0, 85), (1, 78), (2, 70), (-1, 0.66)]:
        wrong = good.copy()
        wrong[idx] = value
        assert check(wrong[None]) is None


def test_two_encoders_can_join_split_groups_but_not_competing_or_concurrent_faces():
    import numpy as np

    from tools.track_compare import reconcile_views

    rows = [{"spans": [[i * 100, i * 100 + 50]]} for i in range(6)]
    x, y, z = np.eye(3)
    angle = 0.46 * x + np.sqrt(1 - 0.46**2) * y
    groups = [[0, 1], [2, 3], [4, 5]]
    vectors = [x, x, angle, angle, z, z]
    expected = [[0, 1, 2, 3], [4, 5]]
    assert reconcile_views(rows, groups, vectors, vectors) == expected
    assert groups == [[0, 1], [2, 3], [4, 5]]
    # The two groups disagree in the independent encoder.
    assert reconcile_views(rows, groups, vectors, [x, x, y, y, z, z]) == groups
    # Similarity in a single camera angle must not bridge a second rival.
    rival = 0.45 * x + np.sqrt(1 - 0.45**2) * z
    from itertools import permutations

    for order in permutations([angle, rival, x]):
        other = [vector for vector in order for _ in range(2)]
        assert reconcile_views(rows, groups, other, other) == groups
    rows[3]["spans"].append([1, 45])
    assert reconcile_views(rows, groups, vectors, vectors) == groups


def test_face_grouping_recovers_two_views_only_with_independent_agreement(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda data: [-1] * len(data))
    x, y = np.eye(2)
    angle = 0.33 * x + np.sqrt(1 - 0.33**2) * y
    rows = [{"spans": [[0, 100]]}, {"spans": [[200, 300]]}]
    for second, expected in [(x, [[0, 1]]), (y, [])]:
        result = tc.group_observations(
            rows, [0, 0, 1], [(x, x), (second, angle), (x, x)], use_edge=True
        )
        assert result["groups"] == expected


def test_similar_group_centers_without_direct_support_are_not_merged():
    import numpy as np

    from tools.track_compare import reconcile_views

    # A centroid-only rule calls these a close match. No direct pair
    # between the two groups has a high enough similarity.
    basis = np.eye(14)
    groups = [list(range(6)), list(range(6, 12))]
    centers = [basis[12], 0.68 * basis[12] + np.sqrt(1 - 0.68**2) * basis[13]]
    vectors = [np.sqrt(0.57) * centers[i // 6] + np.sqrt(0.43) * basis[i] for i in range(12)]
    rows = [{"spans": [[i * 200, i * 200 + 50]]} for i in range(12)]
    assert reconcile_views(rows, groups, vectors, vectors) == groups


def test_multiple_compatible_views_are_support_not_competing_identities():
    import numpy as np

    from tools.track_compare import reconcile_views

    # Every pair has 0.5 cosine similarity. A fixed margin against the
    # second best match strands the remaining views despite consensus.
    basis = np.eye(31)
    vectors = [(basis[i] + basis[-1]) / np.sqrt(2) for i in range(30)]
    rows = [{"spans": [[i * 200, i * 200 + 120]]} for i in range(30)]
    assert reconcile_views(rows, [[0, 1], [2, 3], [4, 5]], vectors, vectors) == [list(range(30))]
    # With no independent anchor in this pass, don't invent a group.
    assert reconcile_views(rows, [], vectors, vectors) == []


def test_matching_views_can_recover_a_pose_hidden_by_the_group_average():
    import numpy as np

    from tools.track_compare import reconcile_views

    front, side, detail, stranger = np.eye(4)
    turned = 0.55 * front + np.sqrt(1 - 0.55**2) * side
    profile = 0.19 * front + 0.64 * side + np.sqrt(1 - 0.19**2 - 0.64**2) * detail
    gallery = [front, front, turned, turned, profile, profile, stranger, stranger]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(len(gallery))]
    groups = [[0, 1, 2, 3], [4, 5], [6, 7]]
    # Two separate side views match despite a weak average across frontal views.
    assert reconcile_views(rows, groups, gallery, gallery) == [list(range(6)), [6, 7]]
    assert reconcile_views(rows[:5], groups[:1], gallery[:5], gallery[:5]) == [list(range(5))]
    # A single similar view or agreement in only one encoder cannot carry the merge.
    lone = [front, front, front, turned, profile, profile, stranger, stranger]
    assert reconcile_views(rows, groups, lone, lone) == groups
    assert reconcile_views(rows, groups, gallery, lone) == groups
    rows[5]["spans"].append((0, 50))
    assert reconcile_views(rows, groups, gallery, gallery) == groups


def test_pose_support_cannot_choose_between_two_incompatible_lookalikes():
    import numpy as np

    from tools.track_compare import reconcile_views

    a, b, x, y, p = np.eye(5)
    first = 0.55 * a + np.sqrt(1 - 0.55**2) * x
    second = 0.55 * b + np.sqrt(1 - 0.55**2) * y
    view = 0.19 * (a + b) + 0.61 * (x + y) + np.sqrt(1 - 2 * (0.19**2 + 0.61**2)) * p
    gallery = [a, a, first, first, b, b, second, second, view]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(len(gallery))]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert reconcile_views(rows, groups, gallery, gallery) == groups


def test_only_the_reflected_view_balances_color_and_side_lighting():
    import numpy as np

    from tools.edgeface import prepare

    crop = np.full((112, 112, 3), (90, 130, 160), dtype=np.uint8)
    crop[:, :56] //= 4
    original = crop.copy()
    inputs = prepare([crop])
    left, right = (inputs[0] + 1) * 127.5, (inputs[1, :, :, ::-1] + 1) * 127.5
    np.testing.assert_array_equal(crop, original)
    np.testing.assert_allclose(left, original[:, :, ::-1].transpose(2, 0, 1), atol=1e-4)
    assert right[:, :, :20].mean() > left[:, :, :20].mean() * 1.5
    assert np.ptp(right[:, 56, 90]) < np.ptp(left[:, 56, 90]) / 2
    assert right[:, :, :20].mean() < right[:, :, -20:].mean()
    assert np.isfinite(inputs).all() and abs(inputs).max() <= 1

    # The same batch can have unlit, evenly lit and side-lit observations.
    clear = np.full_like(crop, (100, 130, 165))
    mixed = prepare([clear, crop, np.zeros_like(crop)])
    np.testing.assert_array_equal(mixed[0], mixed[1, :, :, ::-1])
    np.testing.assert_array_equal(inputs, mixed[2:4])
    assert np.all(mixed[4:] == -1)


def test_weak_resemblance_between_pose_groups_cannot_merge_lookalikes():
    import numpy as np

    from tools.track_compare import match_pose_groups

    x, y, z = np.eye(3)
    weak = 0.51 * x + np.sqrt(1 - 0.51**2) * y
    a = [x, x, x, weak, weak, weak]
    b = [x, x, x, 0.52 * x + np.sqrt(1 - 0.52**2) * z, 0.52 * x + np.sqrt(1 - 0.52**2) * z, weak]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(6)]
    groups = [[0, 1, 2], [3, 4, 5]]
    assert match_pose_groups(rows, groups, a, b) == groups


def test_three_poses_need_unanimous_secondary_support_for_a_bridge(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda data: [-1] * len(data))
    x, y = np.eye(2)
    left, right = 0.81 * x + 0.58643 * y, 0.81 * x - 0.58643 * y
    rows = [{"spans": [(0, 800)]}, {"spans": [(1000, 2000)]}]

    def attempt(last):
        pairs = [(x, left), (x, x), (last, right), (x, x)]
        return tc.group_observations(rows, [0, 0, 0, 1], pairs, use_edge=True)

    assert attempt(x)["groups"] == [[0, 1]]
    assert attempt(0.42 * x + np.sqrt(1 - 0.42**2) * y)["groups"] == []
    assert attempt(y)["usable"] == [1]


def test_balanced_light_can_join_complete_groups_but_cannot_split_an_original():
    from tools.track_compare import extend_face_groups

    prior = [[0, 1, 2], [3, 4], [5, 6]]
    # Corrected views split one old group and support two independent additions.
    extra = [[0, 1, 7], [2, 8], [3, 4, 9], [10, 11]]
    assert extend_face_groups(prior, extra) == [[0, 1, 2], [5, 6], [3, 4, 9], [10, 11]]
    assert extend_face_groups(prior, [[0, 1, 2, 3, 4, 7]]) == [[5, 6], [0, 1, 2, 3, 4, 7]]
    assert prior == [[0, 1, 2], [3, 4], [5, 6]]


def test_lighting_retry_reuses_the_original_and_only_encodes_changed_reflections():
    from types import SimpleNamespace

    import numpy as np

    from tools.edgeface import EdgeFace

    model = EdgeFace.__new__(EdgeFace)
    batches = []

    def infer(outputs, data):
        batch = data["image"]
        batches.append(len(batch))
        return [np.eye(len(batch), 512, dtype=np.float32)]

    model.session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="image")], run=infer)
    normal = np.full((112, 112, 3), 125, dtype=np.uint8)
    dim = normal // 3
    pairs = model.embed_views([normal, dim])
    assert batches == [4, 1]
    assert pairs[0].original is pairs[0].balanced
    assert not np.array_equal(pairs[1].original, pairs[1].balanced)
    assert np.isclose(np.linalg.norm(pairs[1].balanced), 1)


def test_repeated_groups_with_moderate_similarity_can_reunite_across_four_angles():
    from itertools import permutations

    import numpy as np

    from tools.track_compare import reconcile_views

    basis = np.eye(5)
    groups = [[i, i + 1] for i in range(0, 8, 2)]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(8)]

    def evidence(order, similarity):
        # Within each view two tracks match. Between views there are several
        # equally plausible candidates, each corroborated by both encoders.
        return [
            np.sqrt(similarity) * basis[4] + np.sqrt(1 - similarity) * basis[i]
            for i in order
            for _ in range(2)
        ]

    for order in permutations(range(4)):
        edge = evidence(order, 0.415)
        second = evidence(order, 0.36)
        assert reconcile_views(rows, groups, edge, second) == [list(range(8))]
        assert reconcile_views(rows, groups, edge, evidence(order, 0.30)) == groups
    rows[7]["spans"].append((10, 30))
    result = reconcile_views(rows, groups, edge, second)
    assert all(not {0, 7}.issubset(g) for g in result)


def test_group_threshold_cannot_join_two_weak_singles_or_override_an_unmeasured_member():
    import numpy as np

    from tools.track_compare import reconcile_views

    x, y = np.eye(2)
    view = 0.414 * x + np.sqrt(1 - 0.414**2) * y
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(4)]
    edge = [x, x, view, view]
    assert reconcile_views(rows[:2], [], [x, view], [x, view]) == []
    prior = [[0, 1], [2, 3]]
    assert reconcile_views(rows, prior, [None, x, view, view], edge) == prior


def test_one_weak_pair_needs_independent_matches_for_every_track_on_both_sides():
    import numpy as np

    from tools.track_compare import reconcile_views

    front, side, stranger = np.eye(3)
    left, right = [0.73 * front + sign * np.sqrt(1 - 0.73**2) * side for sign in (-1, 1)]
    groups = [list(range(8)), list(range(8, 16))]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(16)]
    recordings = [front] * 7 + [left] + [front] * 7 + [right]
    assert left @ right < 0.17
    assert reconcile_views(rows, groups, recordings, recordings) == [list(range(16))]
    # A whole unmatched track, including one supported in only one model, blocks it.
    other = recordings[:-1] + [stranger]
    assert reconcile_views(rows, groups, other, recordings) == groups
    assert reconcile_views(rows, groups, recordings, other) == groups
    rows[14]["spans"].append((50, 95))
    assert reconcile_views(rows, groups, recordings, recordings) == groups


def test_independently_confirmed_conflicting_views_can_be_separated_but_never_assigned(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda xs: [-1] * len(xs))
    a, b, c = np.eye(3)
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(7)]
    owners = [0, 0, 1, 2, 3, 4, 5, 6]

    def check(first, second, others):
        return tc.group_observations(rows, owners, [first, second] + others, use_edge=True)

    others = [(a, a)] * 3 + [(b, b)] * 3
    report = check((a, a), (b, b), others)
    # The appearance is positively inconsistent. Leaving it separate allows
    # the correctly measured remainder of an old automatic group to regroup.
    assert report["groups"] == [[1, 2, 3], [4, 5, 6]]
    assert report["usable"] == list(range(7))
    old = {i: {"group_id": i // 2} for i in range(7)}
    from indexer.api.routes.auto_groups import face_changes

    assert face_changes(old, report["groups"], set(report["usable"])) == [[1, 2, 3], [4, 5, 6], [0]]
    assert 0 not in check((a, a), (a, b), others)["usable"]
    assert 0 not in check((a, a), (c, c), others)["usable"]
    assert 0 not in check((a, a), (b, b), others[:-1] + [(c, c)])["usable"]
    assert 0 not in check((None, None), (b, None), others)["usable"]


def test_soft_join_preserves_original_group_and_reports_light_only_evidence(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc
    from tools.edgeface import LightingPair

    monkeypatch.setattr(main_faces, "cluster_faces", lambda xs: [-1] * len(xs))
    x, y, z = np.eye(3)
    dim = 0.41 * x + np.sqrt(1 - 0.41**2) * y
    support = 0.37 * x + np.sqrt(1 - 0.37**2) * y
    pairs = [
        (x, LightingPair(x, x)),
        (x, LightingPair(x, x)),
        (support, LightingPair(z, dim)),
        (support, LightingPair(-z, dim)),
    ]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(3)]
    result = tc.group_observations(rows, [0, 1, 2, 2], pairs, use_edge=True)
    assert result["groups"] == [[0, 1, 2]]
    assert result["usable"] == [0, 1, 2]


def test_confirmed_groups_merge_before_a_lonely_view_can_block_their_timeline(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda xs: [-1] * len(xs))
    x, y, z = np.eye(3)
    other = 0.415 * x + np.sqrt(1 - 0.415**2) * y
    single = 0.445 * x + np.sqrt(1 - 0.445**2) * z
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(5)]
    rows[4]["spans"] = [(405, 490)]
    # One isolated match is closer to the first group but co-occurs with
    # the second. Both groups have multiple independent observations.
    pairs = [(x, x), (x, x), (other, other), (other, other), (single, single)]
    report = tc.group_observations(rows, range(5), pairs, use_edge=True)
    assert report["groups"] == [[0, 1, 2, 3]]


def test_large_consistent_groups_get_priority_over_a_smaller_overlapping_match(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda xs: [-1] * len(xs))
    x, y, z = np.eye(3)
    other = 0.415 * x + np.sqrt(1 - 0.415**2) * y
    extra = 0.450 * x + np.sqrt(1 - 0.450**2) * z
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(19)]
    rows[16]["spans"] = [(1600, 1650)]
    descriptors = [x] * 8 + [other] * 8 + [extra] * 3
    report = tc.group_observations(rows, range(19), [(v, v) for v in descriptors], use_edge=True)
    assert report["groups"] == [list(range(16)), [16, 17, 18]]


def test_dense_group_requires_some_support_for_every_view_and_repeats_for_nine_in_ten():
    import numpy as np

    from tools.track_compare import reconcile_views

    x, y, z = np.eye(3)
    side = 0.23 * x + np.sqrt(1 - 0.23**2) * y
    opposite = np.sqrt(1 - 0.11**2) * x - 0.11 * y
    near = 0.8 * x + 0.6 * y
    observations = [x] * 11 + [side] + [x] * 4 + [opposite, near]
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(18)]
    groups = [list(range(12)), list(range(12, 18))]

    def join(evidence):
        return reconcile_views(rows, groups, evidence, evidence, groups_only=True)

    assert join(observations) == [list(range(18))]
    observations[11] = 0.23 * x + np.sqrt(1 - 0.23**2) * z
    observations[16] = np.sqrt(1 - 0.11**2) * x - 0.11 * z
    assert join(observations) == groups


def test_consistent_side_view_can_use_independent_neighbours_in_a_large_group(monkeypatch):
    import numpy as np

    from tools import main_faces
    from tools import track_compare as tc

    monkeypatch.setattr(main_faces, "cluster_faces", lambda data: [-1] * len(data))
    x, side, other, noise = np.eye(4)
    turned = 0.65 * x + np.sqrt(1 - 0.65**2) * side

    # The group is mostly frontal. Repeated turned views independently
    # support a profile that falls below the group's average cutoff.
    def profile(front, detail):
        return front * x + detail * side + np.sqrt(1 - front**2 - detail**2) * noise

    rows = [{"spans": [(i * 1000, i * 1000 + 500)]} for i in range(8)]
    known = [x, x, x, turned, turned, other, other]

    def run(e, s):
        pairs = [(v, v) for v in known] + [(s, e)]
        return tc.group_observations(rows, range(8), pairs, use_edge=True)["groups"]

    angle = profile(0.30, 0.38)
    corroboration = profile(0.32, 0.36)
    assert run(angle, corroboration) == [[0, 1, 2, 3, 4, 7], [5, 6]]
    assert run(angle, other) == [[0, 1, 2, 3, 4], [5, 6]]
    rows[7]["spans"].append((0, 10))
    assert run(angle, corroboration) == [[0, 1, 2, 3, 4], [5, 6]]


def test_profile_rescue_cannot_join_established_lookalike_groups_or_choose_a_tie():
    import numpy as np

    from tools.track_compare import supported_profiles

    x, y, z = np.eye(3)
    rival = 0.43 * x + np.sqrt(1 - 0.43**2) * y
    possible = 0.43 * x + np.sqrt(1 - 0.43**2) * z
    vectors = [x] * 4 + [rival] * 4
    rows = [{"spans": [(100 * i, 100 * i + 50)]} for i in range(9)]
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert supported_profiles(rows[:8], groups, vectors, vectors) == groups
    tied = [x] * 4 + [x] * 4 + [possible]
    assert supported_profiles(rows, groups, tied, tied) == groups
    # Check an overlapping competitor before eliminating it from consideration.
    rows[-1]["spans"].append((400, 420))
    assert supported_profiles(rows, groups, tied, tied) == groups


def test_outlying_single_view_needs_three_confirmations_and_an_established_anchor():
    import numpy as np

    from tools.track_compare import supported_profiles

    x, y, z = np.eye(3)
    odd = 0.10 * x + np.sqrt(0.99) * y
    good = 0.54 * x + np.sqrt(1 - 0.54**2) * y
    weak = 0.29 * x + np.sqrt(1 - 0.29**2) * y
    rows = [{"spans": [(i * 200, i * 200 + 100)]} for i in range(9)]
    groups = [list(range(6)), [6, 7]]
    views = [good] * 4 + [weak, odd, z, z, x]
    assert supported_profiles(rows, groups, views, views) == [[0, 1, 2, 3, 4, 5, 8], [6, 7]]
    views[2] = views[3] = weak
    assert supported_profiles(rows, groups, views, views) == groups


def test_query_faces_require_disjoint_tracks_and_never_group_all_noise(monkeypatch):
    import numpy as np

    from tools.query_faces import group_vectors

    rows = [{"spans": [(i * 1000, i * 1000 + 400)]} for i in range(9)]
    x, y, z, w = np.eye(4)
    # The model runtime exercises real HDBSCAN in tools.check_query_faces.
    monkeypatch.setattr(
        "tools.query_faces.density", lambda bank: np.array([0, 0, 0, 1, 1, 1, -1, -1])[: len(bank)]
    )
    vectors = [x, x, x, y, y, y, z, w, None]
    result = group_vectors(rows, vectors)
    assert result["groups"] == [[0, 1, 2], [3, 4, 5]]
    assert result["usable"] == list(range(8))
    rows[2]["spans"].append((100, 200))
    result = group_vectors(rows, vectors)
    assert all(not {0, 2} <= set(g) for g in result["groups"])
    assert group_vectors(rows[:4], [x, y, z, w])["groups"] == []


def test_query_faces_global_noise_fallback_and_distinct_samples(monkeypatch):
    import numpy as np

    from tools.query_faces import group_vectors

    rows = [{"spans": [(i * 1000, i * 1000 + 400)]} for i in range(8)]
    x, y, z, w = np.eye(4)
    vectors = [x, x, y, y, z, z, w, w]
    monkeypatch.setattr("tools.query_faces.density", lambda data: np.full(len(data), -1))
    monkeypatch.setattr(
        "tools.query_faces.average", lambda data: np.array([0, 0, 1, 1, 2, 2, 3, 3])
    )
    result = group_vectors(rows, vectors)
    assert result["model"].endswith("average linkage")
    assert result["groups"] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    monkeypatch.setattr("tools.query_faces.density", lambda data: np.zeros(len(data), dtype=int))
    assert group_vectors(rows[:2], [x, x])["groups"] == [[0, 1]]
    assert group_vectors(rows[:2], [None, x])["usable"] == [1]
    assert group_vectors(rows[:2], [x, np.zeros_like(x)])["groups"] == []


def test_query_faces_alignment_normalization_and_ambiguous_reacquisition():
    import numpy as np

    from tools import query_faces as q

    landmarks = q.TEMPLATE * 1.25 + np.array([13, 23])
    matrix = q.transform(landmarks)
    np.testing.assert_allclose(landmarks @ matrix[:, :2].T + matrix[:, 2], q.TEMPLATE, atol=0.001)
    assert q.transform(np.zeros((5, 2))) is None
    a = np.array([10, 10, 70, 70] + list(landmarks.flat) + [0.92])
    b = np.array([11, 10, 71, 70] + list(landmarks.flat) + [0.97])
    assert q.choose([a, b], [10, 10, 70, 70]) is None
    assert q.choose([a], [60, 60, 130, 130]) is None
    assert q.choose([a], [10, 10, 70, 70]) is a
    example = np.full((112, 112, 3), [0, 128, 255], dtype=np.uint8)
    data = q.prepare([example])
    assert data.shape == (1, 3, 112, 112)
    np.testing.assert_allclose(data[0, :, 0, 0], [1, 0.5 / 127.5, -1], atol=1e-6)


def test_query_faces_support_additions_without_splitting_existing_groups():
    import numpy as np

    from tools.query_faces import combine

    rows = [{"spans": [(i * 1000, i * 1000 + 400)]} for i in range(9)]
    x, y, z = np.eye(3)
    side = 0.66 * x + np.sqrt(1 - 0.66**2) * z
    signals = [x, x, x, side, side, y, y, side, y]
    established = [[0, 1, 2], [3, 4], [5, 6]]
    proposals = [[0, 1, 3, 4, 7], [5, 6, 8]]
    expected = [[0, 1, 2, 3, 4, 7], [5, 6, 8]]
    assert combine(rows, established, proposals, signals) == expected
    # A single bridge cannot connect two different established identities.
    assert combine(rows, established, [[2, 3], [5, 8]], signals) == [[0, 1, 2], [5, 6, 8], [3, 4]]
    rows[7]["spans"].append((0, 50))
    result = combine(rows, established, proposals, signals)
    assert not any(0 in g and 7 in g for g in result)
    assert combine(rows, established, [[2, 5, 6]], signals) == established
    assert established == [[0, 1, 2], [3, 4], [5, 6]]


def test_scrfd_score_floor_is_specific_to_opted_in_face_worker():
    import pytest

    from indexer.worker.stages.tracks import unpack

    frame = [0, 200, 0, 1, 1000, True, [[[0.05, 0.05, 0.25, 0.35], 0.6]]]
    with pytest.raises(ValueError, match="Invalid detection"):
        unpack("face", [frame], 0, 200)
    rows = unpack("face", [frame], 0, 200, query_face=True)
    assert rows[0]["method"] == "scrfd-10g/buffalo_l+yunet"
    assert rows[0]["detections"][0]["score"] == 0.6
    frame[-1][0][-1] = 0.49
    with pytest.raises(ValueError, match="Invalid detection"):
        unpack("face", [frame], 0, 200, query_face=True)


def test_query_decompose_is_explicit_and_needs_all_models(monkeypatch):
    from indexer.media import grouping

    available = {"edgeface", "face_comparison", "buffalo_l"}
    monkeypatch.setattr(grouping, "installed", available.__contains__)
    for option, method in [
        ("hybrid", "face_dbscan_edge"),
        ("main", "face_dbscan"),
        ("query-decompose", "face_query_decompose"),
    ]:
        monkeypatch.setattr(grouping.settings, "face_grouping", option)
        assert grouping.face_method() == method
    available.remove("buffalo_l")
    assert grouping.face_method() == "face_dbscan_edge"
    available.add("buffalo_l")
    available.remove("edgeface")
    assert grouping.face_method() == "face_dbscan"


def test_isolated_pairs_need_arcface_support_and_do_not_bridge_appearances(monkeypatch):
    import numpy as np

    from tools.query_faces import group_vectors, supported_seeds

    x, y = np.eye(2)
    unrelated = 0.36 * x + np.sqrt(1 - 0.36**2) * y
    related = 0.45 * x + np.sqrt(1 - 0.45**2) * y
    assert supported_seeds([[0, 1], [2, 3]], [x, unrelated, x, related]) == [[2, 3]]
    rows = [{"start_ms": i * 1000, "end_ms": i * 1000 + 200} for i in range(2)]
    monkeypatch.setattr("tools.query_faces.density", lambda data: np.zeros(len(data), dtype=int))
    assert group_vectors(rows, [x, related])["groups"] == []
    assert group_vectors(rows, [x, unrelated], ingest=True)["groups"] == []
    assert group_vectors(rows, [x, x], ingest=True)["groups"] == [[0, 1]]
    rows[1] = rows[0]
    assert group_vectors(rows, [x, x], ingest=True)["groups"] == []


def test_query_compare_deduplicates_views_and_routes_to_review(monkeypatch):
    import numpy as np

    from tools import query_faces as q
    from tools import track_compare as tc

    box = {"xyxy": [0.2, 0.2, 0.4, 0.4]}
    rows = [{"start_ms": i * 500, "end_ms": i * 500 + 100, "box": box} for i in range(4)]
    measured = []

    def extract(path, samples):
        measured.extend(s["start_ms"] for s in samples)
        x, y = np.eye(2)
        return [(v, None, None) for v in (x, x, y, None)], 0.5

    monkeypatch.setattr(q, "extract", extract)
    monkeypatch.setattr(tc, "group_observations", lambda *a, **kw: {"groups": [], "usable": []})
    inputs = [{**item, "examples": [item, item]} for item in rows]
    report = q.compare("video", inputs, "automatic", ingest=True)
    assert measured == [0, 500, 1000, 1500]
    assert report == {
        "model": "ArcFace + gallery",
        "groups": [[0, 1]],
        "usable": [0, 1, 2],
        "compared": 3,
        "primary": 1,
    }
    assert q.compare("video", inputs, "anchor") == {
        "model": "ArcFace",
        "groups": [1],
        "usable": [0, 1, 2],
    }
    assert q.compare("video", inputs, "clusters")["groups"] == [[0, 1]]


def test_prior_links_are_only_candidates_and_must_survive_new_measurements(monkeypatch):
    import numpy as np

    from tools import query_faces as q
    from tools import track_compare as tc

    x, y = np.eye(2)
    rows = [{"spans": [(i * 300, i * 300 + 100)], "prior": i // 2} for i in range(6)]
    monkeypatch.setattr(tc, "group_observations", lambda *a, **kw: {"groups": [], "usable": []})
    monkeypatch.setattr(q, "density", lambda data: np.arange(len(data)))
    views = [(v, None, None) for v in (x, x, x, y, y, y)]
    rows[5]["spans"] = rows[4]["spans"]
    assert q.fuse(rows, range(len(rows)), views)["groups"] == [[0, 1]]


def test_large_consistent_candidate_is_not_discarded_or_joined_through_an_outlier():
    import numpy as np

    from tools.query_faces import combine

    rows = [{"spans": [(i * 1000, i * 1000 + 500)]} for i in range(81)]
    x, y = np.eye(2)
    # One outlier must not absorb the other 80 tracks or invalidate the whole proposal.
    assert combine(rows, [], [list(range(81))], [y] + [x] * 80) == [list(range(1, 81))]
    rows[-1]["spans"] = rows[1]["spans"]
    assert combine(rows, [], [list(range(81))], [y] + [x] * 80) == [list(range(1, 80))]


def test_partial_prior_does_not_hold_back_independent_face_matches(monkeypatch):
    import numpy as np

    from tools import query_faces as q
    from tools import track_compare as tc

    rows = [{"spans": [(i * 100, i * 100 + 50)], "prior": key} for i, key in enumerate("aabbcc")]
    x = np.array([1.0, 0.0])
    failed = (None, None, None)
    views = [failed] + [(x, x, x)] * 5

    def cluster(rows, owners, pairs, **kwargs):
        ids = [i for i, (s, _) in zip(owners, pairs, strict=True) if s is not None]
        return {"groups": [ids], "usable": ids}

    monkeypatch.setattr(tc, "group_observations", cluster)
    monkeypatch.setattr(q, "density", lambda data: np.zeros(len(data), dtype=int))
    report = q.fuse(rows, list(range(6)), views)
    assert report["compared"] == 5
    assert report["usable"] == [2, 3, 4, 5]
    assert report["groups"] == [[2, 3, 4, 5]]
    tracks = {k: {"group_id": row["prior"]} for k, row in enumerate(rows)}
    assert auto_groups.face_changes(tracks, report["groups"], set(report["usable"])) == [
        [2, 3, 4, 5]
    ]
    # Even the complete matching track in group a cannot provide a bridge.
    assert views[1][0] is x


def test_reunite_confirmed_prior_groups_across_pose_without_relaxing_pair_matches():
    import numpy as np

    from tools import query_faces as q

    rows = [{"spans": [(i * 100, i * 100 + 50)]} for i in range(9)]
    previous = [[0, 1, 2, 3], [4, 5, 6, 7]]
    # Orthogonal pose components leave only 0.36 direct similarity. There
    # are many independent witnesses but no match between isolated pairs.
    basis = np.eye(11)
    vectors = [0.60 * basis[0] + 0.80 * basis[i + 1] for i in range(8)] + [basis[-1]]
    measurements = [(v, v, v) for v in vectors]
    owners = list(range(9))
    assert q.combine(rows, [], previous, vectors) == []

    def rebuild():
        return q.regroup_profiles(rows, [], previous, owners, measurements, vectors)

    assert rebuild() == [list(range(8))]
    # Temporal conflicts and even one dissenting model veto the union.
    rows[7]["spans"] = rows[0]["spans"]
    assert [sorted(g) for g in rebuild()] == previous
    rows[7]["spans"] = [(700, 750)]
    for i in previous[1]:
        measurements[i] = (vectors[i], vectors[i], 0.6 * basis[9] + 0.8 * basis[i + 1])
    assert rebuild() == previous
    # A prior containing two different people is not an identity label.
    previous[:] = [[0, 1, 2, 8]]
    assert rebuild() == []


def test_revalidated_groups_take_priority_over_a_conflicting_new_sighting():
    import numpy as np

    from tools import query_faces as q

    rows = [{"spans": [(i * 100, i * 100 + 50)]} for i in range(8)]
    rows[6]["spans"] = rows[4]["spans"]
    v = np.array([1.0, 0.0])
    x = np.array([0.0, 1.0])
    observations = [(v, v, v)] * 8 + [(x, x, x)]
    owners = [*range(8), 7]
    # The last track switches faces. Its two samples must never vote for
    # either identity or keep the remaining members from coming together.
    arc = q.representatives(len(rows), owners, [a for a, _, _ in observations], 0.35)
    assert arc[-1] is None
    result = q.regroup_profiles(
        rows, [[0, 1, 2, 6], [3, 4, 5]], [[0, 1, 2, 7], [3, 4, 5]], owners, observations, arc
    )
    assert result == [[0, 1, 2, 3, 4, 5]]


def test_equally_plausible_incompatible_face_groups_remain_separate():
    import numpy as np

    from tools import query_faces as q

    rows = [{"spans": [(i * 100, i * 100 + 50)]} for i in range(9)]
    x, y = np.eye(2)
    v = [x] * 3 + [(x + y) / np.sqrt(2)] * 3 + [y] * 3
    groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    for ordered in (groups, groups[::-1]):
        assert q.join_profiles(rows, ordered.copy(), [v, v, v]) == ordered
    # Equally similar faces appearing together are also competing identities.
    rows[6]["spans"] = rows[0]["spans"]
    v = [x] * 9
    assert q.join_profiles(rows, groups.copy(), [v, v, v]) == groups


def test_two_unrelated_subgroups_cannot_confirm_an_incorrect_prior():
    import numpy as np

    from tools import query_faces as q

    rows = [{"spans": [(i * 100, i * 100 + 50)]} for i in range(8)]
    x, y = np.eye(2)
    v = [x] * 4 + [y] * 4
    # Each sample has a high score to the pooled mean, even without
    # itself. There is nevertheless zero support between the two halves.
    correct = [[0, 1, 2, 3], [4, 5, 6, 7]]
    result = q.regroup_profiles(
        rows, correct, [list(range(8))], range(8), [(p, p, p) for p in v], v
    )
    assert result == correct
