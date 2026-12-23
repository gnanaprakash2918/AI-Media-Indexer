"""Search evidence in authorized batches without crossing a source or generation."""

from uuid import uuid4

from sqlalchemy import event

from indexer.api.routes.sequence import Sequence, Step, sequence
from indexer.db import tables as t


async def add_cues(db, scope, revision, generation, words):
    stream, part = uuid4(), uuid4()
    media = dict(**scope, revision_id=revision)
    await db.execute(
        t.streams.insert().values(
            **media, id=stream, kind="subtitle", codec="srt", tb_num=1, tb_den=1000, details={}
        )
    )
    await db.execute(
        t.partitions.insert().values(
            **media,
            id=part,
            channel="subtitle",
            digest="test",
            clock_ref=stream,
            start_ms=0,
            end_ms=4000,
            start_pts=0,
            end_pts=4000,
            continuity_id="0",
        )
    )
    if generation:
        await db.execute(
            t.publications.insert().values(
                **scope, generation_id=generation, partition_id=part, checks={}
            )
        )
    first_id = uuid4()
    for i, (start, word) in enumerate(words):
        await db.execute(
            t.observations.insert().values(
                **media,
                id=first_id if i == 0 else uuid4(),
                partition_id=part,
                stream_id=stream,
                channel="subtitle",
                text=word,
                language="und",
                uncertainty={},
                provider_key="test",
                provenance="fixture",
                start_ms=start,
                end_ms=start + 100,
                start_pts=start,
                end_pts=start + 100,
                continuity_id="0",
            )
        )
    return first_id


async def test_sequence_reads_corrected_subtitles_once_per_approved_page(search_catalog):
    db, user, scope, generation, videos, revisions = search_catalog
    first, then = (100, "Straße"), (250, "தமிழ்")
    for i in (0, 1, 2, 127, 128, 129):
        await add_cues(db, scope, revisions[i], None if i == 2 else generation, [first, then])
    await add_cues(db, scope, revisions[3], generation, [first])
    await add_cues(db, scope, revisions[4], generation, [then])
    edited = await add_cues(db, scope, revisions[5], generation, [(100, "Original"), then])
    await db.execute(
        t.corrections.insert().values(
            **scope,
            target_ref=edited,
            expected_revision=0,
            new_revision=1,
            action="replace",
            patch={"text": first[1]},
            actor=user["principal_id"],
            reason_code="test",
            idempotency_key=str(uuid4()),
        )
    )
    for i, purpose in enumerate(("playback", "search")):
        await db.execute(
            t.reviews.update()
            .where(t.reviews.c.revision_id == revisions[i], t.reviews.c.purpose == purpose)
            .values(decision="unavailable")
        )
    body = Sequence(
        first=Step(channel="subtitle", query="STRASSE"),
        then=Step(channel="subtitle", query=then[1]),
        gap_ms=50,
    )
    statements = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: statements.append(1))
    result = await sequence(body, user, db)
    hits = result["items"]
    assert [h["video_id"] for h in hits] == [videos[i] for i in (5, 127, 128, 129)]
    assert all(h["first"]["label"] == first[1] and h["gap_ms"] == 50 for h in hits)
    assert not result["partial"] and not result["visual"]
    assert len(statements) <= 6
    assert not (await sequence(body.model_copy(update={"gap_ms": 49}), user, db))["items"]
    selected = body.model_copy(update={"video_id": videos[-1]})
    assert (await sequence(selected, user, db))["items"] == hits[-1:]
    stale = await sequence(body, dict(user, epoch=1), db)
    assert stale["partial"] and not stale["items"]


async def test_sequence_preserves_frame_columns_and_reports_missing_coverage(
    search_catalog, monkeypatch
):
    import numpy as np

    from indexer.api.routes import sequence as route
    from indexer.providers.local import image_space

    db, user, scope, generation, videos, revisions = search_catalog
    vectors = np.eye(2, 768, dtype="<f4")

    async def embed(query):
        return vectors[0 if query == "before" else 1]

    monkeypatch.setattr(route, "enabled", lambda: True)
    monkeypatch.setattr(route, "question_vector", embed)
    await db.execute(
        t.frame_batches.insert(),
        [
            dict(
                **scope,
                revision_id=r,
                space=image_space(),
                ordinal=0,
                times_ms=[100, 350],
                embeddings=vectors.tobytes(),
            )
            for r in revisions[:-1]
        ],
    )
    for i in (0, 128, 129):
        await add_cues(db, scope, revisions[i], generation, [(200, "ready")])
    left = Step(channel="frame", query="before")
    right = Step(channel="frame", query="after")
    cue = Step(channel="subtitle", query="ready")
    queries = []
    event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
    result = await sequence(Sequence(first=left, then=right), user, db)
    assert result["visual"] and result["partial"]
    assert [h["video_id"] for h in result["items"]] == videos[:24]
    assert len(queries) <= 6
    for first, then in ((cue, right), (left, cue)):
        queries.clear()
        result = await sequence(Sequence(first=first, then=then), user, db)
        assert result["partial"]
        assert [h["video_id"] for h in result["items"]] == [videos[0], videos[128]]
        assert len(queries) <= 8
    result = await sequence(Sequence(first=right, then=left, video_id=videos[0]), user, db)
    assert not result["items"] and not result["partial"]
