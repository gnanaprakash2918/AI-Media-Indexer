"""Cross-source paging and sequence evidence for reviewed local tracks."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import event

from indexer.api.routes.sequence import Sequence, Step, sequence
from indexer.api.routes.tracks import matches
from indexer.db import tables as t
from indexer.search.track_ids import TrackRef


async def populate(db, user, scope, revisions):
    jobs = [uuid4() for _ in revisions]
    tracks = [uuid4() for _ in revisions]
    await db.execute(
        t.streams.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                kind="video",
                codec="fixture",
                tb_num=1,
                tb_den=1000,
                details={},
            )
            for r in revisions
        ],
    )
    await db.execute(
        t.uploads.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                principal_id=user["principal_id"],
                name_display="generated",
                size=1,
                part_size=1,
                kind="media",
                language="und",
                state="complete",
                expires_at=datetime.now(UTC),
            )
            for r in revisions
        ],
    )
    await db.execute(
        t.reviews.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                start_ms=0,
                end_ms=4000,
                decision="nonpersonal",
                reviewer=user["principal_id"],
                purpose="object",
                modality="all",
            )
            for r in revisions
        ],
    )
    await db.execute(
        t.jobs.insert(),
        [
            dict(
                **scope,
                id=j,
                revision_id=r,
                work_key=str(j),
                stage="object",
                input_version="1",
                state="committed",
            )
            for j, r in zip(jobs, revisions, strict=True)
        ],
    )
    await db.execute(
        t.tracks.insert(),
        [
            dict(
                **scope,
                id=k,
                revision_id=r,
                session_id=j,
                kind="object",
                birth_key="1",
                label="Blue box",
                state="active",
            )
            for k, j, r in zip(tracks, jobs, revisions, strict=True)
        ],
    )
    await db.execute(
        t.fragments.insert(), [fragment(scope, k, ms) for k in tracks for ms in (100, 300)]
    )
    await db.execute(
        t.reviews.update()
        .where(t.reviews.c.revision_id == revisions[0], t.reviews.c.purpose == "object")
        .values(decision="unavailable")
    )
    return tracks


def fragment(scope, track, ms):
    return dict(
        **scope,
        track_id=track,
        continuity_id="0",
        start_pts=ms,
        end_pts=ms + 1,
        start_ms=ms,
        end_ms=ms + 1,
        confidence=0.9,
        method="fixture",
    )


async def test_track_pages_batch_queries_and_preserve_source_order(search_catalog):
    db, user, scope, _, videos, revisions = search_catalog
    tracks = await populate(db, user, scope, revisions)
    queries = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
    assert await matches(db, user, "object", selector="absent") == {"items": [], "more": False}
    assert len(queries) <= 2
    queries.clear()
    result = await matches(db, user, "object", selector="BOX", offset=253, limit=3)
    assert result["more"]
    assert [(item["video_id"], item["start_ms"]) for item in result["items"]] == [
        (videos[127], 300),
        (videos[128], 100),
        (videos[128], 300),
    ]
    assert len(queries) <= 12
    last = await matches(db, user, "object", selector="box", offset=256, limit=2)
    assert not last["more"] and [i["id"] for i in last["items"]] == [tracks[-1]] * 2
    spans = {videos[2]: [(98, 101)], videos[3]: [(300, 301)]}
    overlap = await matches(db, user, "object", video_ids=list(spans), spans=spans)
    assert [(i["id"], i["start_ms"]) for i in overlap["items"]] == [
        (tracks[2], 100),
        (tracks[3], 300),
    ]
    exact = await matches(db, user, "object", selector=TrackRef(tracks[2]))
    assert len(exact["items"]) == 2 and all(i["id"] == tracks[2] for i in exact["items"])
    assert not (await matches(db, user, "object", selector=TrackRef(tracks[0])))["items"]


async def test_sequence_track_cap_is_per_recording_and_reports_truncation(search_catalog):
    db, user, scope, _, videos, revisions = search_catalog
    tracks = await populate(db, user, scope, revisions)
    await db.execute(
        t.fragments.insert(), [fragment(scope, tracks[1], ms) for ms in range(500, 1500)]
    )
    queries = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
    body = Sequence(
        first=Step(channel="object", query="Blue"), then=Step(channel="object", query="box")
    )
    result = await sequence(body, user, db)
    assert result["partial"] and len(result["items"]) == 24
    assert result["items"][0]["video_id"] == videos[1]
    assert any(item["video_id"] == videos[2] for item in result["items"])
    assert not any(item["video_id"] == videos[0] for item in result["items"])
    # Two source pages. Each checks base access, track permissions, ownership
    # and the two independent selectors without a round trip per recording.
    assert len(queries) <= 16
    selected = await sequence(body.model_copy(update={"video_id": videos[-1]}), user, db)
    assert not selected["partial"] and len(selected["items"]) == 1
    assert selected["items"][0]["first"]["label"] == "Blue box"
    other = dict(user, principal_id=uuid4())
    assert not (await sequence(body, other, db))["items"]
    assert not (await matches(db, other, "object", selector="box"))["items"]
