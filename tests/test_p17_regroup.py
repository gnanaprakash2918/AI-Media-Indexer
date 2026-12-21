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
        # Five existing pairs, one unmatched singleton, no names, detaches or unknowns.
        assert len(keys) == 6
        assert len(before) == 11
        assert sorted(len(row["spans"]) for row in samples) == [1, 2, 2, 2, 2, 2]
        if kind == "face":
            assert all(len(row["examples"]) == 3 for row in samples)
        pairs = [key for key, row in zip(keys, samples, strict=True) if len(row["spans"]) == 2]
        merged = auto_groups.expand(before, [pairs])
        assert len(merged) == 1 and set(merged[0]) == {by_key[str(i)] for i in range(10)}
        await grouping.persist(db, owner, before, merged)
        after, evidence = await auto_groups.snapshot(db, owner, source, kind)
        assert set(before) == set(after)
        assert not auto_groups.unchanged(before, after)
        assert len(grouping.samples(kind, evidence)[0]) == 2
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
        await worker.erase(db, owner, revision, kind, selected=[target])
        assert not await db.scalar(
            select(t.corrections.c.id).where(t.corrections.c.target_ref == fragment)
        )
        await db.rollback()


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
