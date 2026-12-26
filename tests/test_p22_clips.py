from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest
from fastapi import HTTPException

from indexer.api.routes import clip_search as search


def hit(start, score, video=1):
    return search.Hit(video, video, "Sample", 10000, start, score)


def test_clip_review_allocates_one_slot_per_event_before_repeats(monkeypatch):
    monkeypatch.setattr(search, "LIMIT", 2)
    scene = uuid4()
    a = hit(0, 0.9)._replace(scene=scene)
    b = hit(2000, 0.8)._replace(scene=scene)
    c = hit(6000, 0.7)._replace(scene=uuid4())
    assert search.shortlist([b, a]) == [a, b]
    assert search.shortlist([b, c, a]) == [a, c]
    assert search.shortlist([*search.shortlist([b, a]), c]) == [a, c]
    assert search.shortlist([a, hit(0, 0.91, video=2), c])[1] == a


def test_joint_check_culls_weak_hits_and_suppresses_overlapping_windows_per_video():
    rows = [hit(0, 0.9), hit(2000, 0.7), hit(4000, 0.6), hit(6000, 0.5), hit(2000, 0.4, video=2)]
    result = search.accepted(rows, [0.11, 0.95, 0.8, 0.6, 0.76])
    assert [(row["video_id"], row["start_ms"], row["end_ms"]) for row in result] == [
        (1, 2000, 10000),
        (2, 2000, 6000),
    ]
    assert result[0]["match_end_ms"] == 10000
    # A rejected middle window must not join separate clips.
    separate = search.accepted(rows, [0.95, 0.4, 0.86, 0.1, 0.1])
    assert [(row["start_ms"], row["end_ms"]) for row in separate] == [(0, 4000), (4000, 8000)]
    assert not search.accepted(rows, [0.2, 0.4, 0.5, 0.3, 0.1])


def test_small_verdict_gap_preserves_retrieval_evidence_but_strong_verdict_can_reverse():
    rows = [hit(0, 0.65), hit(2000, 0.61), hit(4000, 0.59), hit(6000, 0.58)]
    near = search.accepted(rows, [0.524, 0.43, 0.46, 0.53])
    assert [x["start_ms"] for x in near] == [0, 6000]
    assert near[0]["score"] > near[1]["score"]
    assert search.accepted(rows, [0.524, 0.43, 0.46, 0.91])[0]["start_ms"] == 6000
    # The first-stage rank cannot promote a rejected clip.
    assert not search.accepted(rows, [0.499, 0.42, 0.37, 0.26])


@pytest.mark.parametrize(
    "scores", [[0.7, 0.6], [float("nan")], [False], [0.3, 0.9], [], [1.001], [-1]]
)
def test_bad_reranker_output_is_not_an_empty_search(scores):
    with pytest.raises(ValueError):
        search.accepted([hit(0, 0.8)], scores)


async def test_stale_clip_cannot_be_released(monkeypatch):
    monkeypatch.setattr(search, "renew", AsyncMock())
    monkeypatch.setattr(
        search, "reviewed", AsyncMock(return_value=SimpleNamespace(revision_id=uuid4()))
    )
    with pytest.raises(HTTPException) as error:
        await search.recheck(None, None, {}, uuid4(), [hit(0, 0.7)])
    assert error.value.status_code == 409


async def test_clip_model_unavailable_is_explicit(monkeypatch):
    monkeypatch.setattr(search.clips, "allowed", lambda: False)
    with pytest.raises(HTTPException) as error:
        await search.find_clips(search.FrameQuery(query="demo"), None, {}, None)
    assert error.value.status_code == 503


async def test_permissions_checked_after_reranking_and_before_return(monkeypatch):
    from contextlib import asynccontextmanager

    checks = []
    generation = uuid4()

    @asynccontextmanager
    async def fresh():
        yield "fresh"

    async def prepare(self, payload):
        import base64

        assert payload == {"queries": ["red bus"]}
        return {"vectors": base64.b64encode(np.eye(1, 768, dtype="<f4")).decode()}

    async def recheck(db, request, user, active, rows):
        checks.append((db, active, len(rows)))
        raise HTTPException(409)

    monkeypatch.setattr(search, "engine", SimpleNamespace(begin=fresh))
    monkeypatch.setattr(search, "snapshot", AsyncMock(return_value=generation))
    monkeypatch.setattr(search.clips.Encoder, "predict", prepare)
    monkeypatch.setattr(search, "enabled", lambda: False)
    monkeypatch.setattr(search, "renew", AsyncMock())
    monkeypatch.setattr(search, "candidates", AsyncMock(return_value=([hit(0, 0.6)], 1, 0)))
    verify = AsyncMock(return_value=[{"title": "private"}])
    monkeypatch.setattr(search, "verify", verify)
    monkeypatch.setattr(search, "recheck", recheck)
    db = AsyncMock()
    with pytest.raises(HTTPException) as error:
        await search.run(search.FrameQuery(query="red bus"), None, {}, db, "gemma")
    db.commit.assert_awaited_once()
    verify.assert_awaited_once()
    assert checks == [("fresh", generation, 1)] and error.value.status_code == 409


async def test_bounded_clip_scores_keep_revision_and_model_scope(monkeypatch):
    from sqlalchemy import select

    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.providers.local import image_space
    from tools.seed import identity, seed

    await seed()
    actor = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    video, revision = uuid4(), uuid4()
    async with engine.connect() as db:
        await db.execute(
            t.sources.insert().values(
                **actor, id=video, title="Example", kind="video", state="published"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **actor,
                id=revision,
                video_id=video,
                version=1,
                object_ref=str(revision),
                object_version="1",
                size=1,
                content_digest="0" * 64,
                duration_ms=8000,
            )
        )
        matrix = np.eye(3, 768, dtype="<f4")
        for space in (search.clips.space("gemma"), image_space()):
            await db.execute(
                t.frame_batches.insert().values(
                    **actor,
                    revision_id=revision,
                    ordinal=0,
                    times_ms=[0, 2000, 4000],
                    space=space,
                    embeddings=matrix.tobytes(),
                )
            )
        row = (
            await db.execute(
                select(
                    t.revisions.c.id,
                    t.revisions.c.video_id,
                    t.revisions.c.duration_ms,
                    t.sources.c.title,
                )
                .join(t.sources, t.revisions.c.video_id == t.sources.c.id)
                .where(t.revisions.c.id == revision)
            )
        ).one()

        async def pages(*args):
            yield [row]

        monkeypatch.setattr(search, "reviewed_pages", pages)
        selected, count, missing = await search.candidates(
            db, actor, None, video, "gemma", matrix[1]
        )
        assert count == 3 and not missing and selected[0].start == 2000
        assert selected[0].revision == revision
        monkeypatch.setattr(search, "LIMIT", 2)
        # The still at the start of the video survives a different model's shortlist.
        await db.execute(
            t.frame_batches.update()
            .where(
                t.frame_batches.c.revision_id == revision, t.frame_batches.c.space == image_space()
            )
            .values(times_ms=[0, 3500, 7100])
        )
        together, _, _ = await search.candidates(
            db, actor, None, video, "gemma", matrix[1] + matrix[2], matrix[0]
        )
        assert [h.start for h in together] == [2000, 0]
        extended, _, _ = await search.candidates(
            db, actor, None, video, "gemma", matrix[1] + matrix[2], matrix[0], depth=3
        )
        assert [h.start for h in extended] == [2000, 0, 4000]
        query = search.FrameQuery(query="demo")
        first, cursor = search.review_page(query, actor, None, extended)
        assert first == together and cursor
        second, done = search.review_page(
            query.model_copy(update={"cursor": cursor}), actor, None, extended
        )
        assert not done and second == extended[2:]
        with pytest.raises(HTTPException) as stale:
            search.review_page(
                query.model_copy(update={"cursor": cursor}), actor, None, extended[1:]
            )
        assert stale.value.status_code == 409
        assert await search.candidates(db, actor, None, video, "qwen", matrix[1]) == ([], 0, 1)
        other = {**actor, "library_id": identity("Workshop")}
        assert await search.candidates(db, other, None, video, "gemma", matrix[1]) == ([], 0, 1)
