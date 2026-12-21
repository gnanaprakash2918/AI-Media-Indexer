"""Synthetic scope and query-count regression for large libraries."""

from time import perf_counter
from uuid import uuid4

import numpy as np
from sqlalchemy import event, select

from indexer.api.routes.search import videos
from indexer.api.routes.similar import scored_sources
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.providers.local import image_space, text_space
from tools.seed import identity, seed


async def test_bulk_search_scope_is_bounded_and_denials_win():
    await seed()
    scope = {"tenant_id": identity("tenantStudio"), "library_id": identity("Studio")}
    ids = [uuid4() for _ in range(100)]
    revisions = [uuid4() for _ in ids]
    async with engine.connect() as db:
        generation = uuid4()
        await db.execute(
            t.generations.insert().values(
                **scope, id=generation, state="active", model_set="fixture"
            )
        )
        await db.execute(
            t.libraries.update()
            .where(t.libraries.c.id == scope["library_id"])
            .values(active_generation_id=generation)
        )
        epoch = await db.scalar(
            select(t.libraries.c.epoch).where(t.libraries.c.id == scope["library_id"])
        )
        user = dict(scope, epoch=epoch)
        await db.execute(
            t.sources.insert(),
            [dict(**scope, id=v, title="Synthetic", kind="video", state="published") for v in ids],
        )
        await db.execute(
            t.revisions.insert(),
            [
                dict(
                    **scope,
                    id=r,
                    video_id=v,
                    version=1,
                    object_ref=str(r),
                    object_version="1",
                    size=1,
                    content_digest="0" * 64,
                    duration_ms=4000,
                )
                for r, v in zip(revisions, ids, strict=True)
            ],
        )

        def review(i, purpose="search", **changes):
            row = dict(
                **scope,
                revision_id=revisions[i],
                start_ms=0,
                end_ms=4000,
                modality="all",
                decision="nonpersonal",
                reviewer=identity("reviewer"),
                purpose=purpose,
                epoch=epoch,
            )
            return row | changes

        await db.execute(
            t.reviews.insert(),
            [review(i) for i in range(97)]
            + [
                review(0, end_ms=1),
                review(1, decision="unavailable"),
                review(97, epoch=epoch + 1),
                review(98, "playback"),
                review(2, "playback"),
            ],
        )
        queries = []
        event.listen(db.sync_connection, "before_cursor_execute", lambda *args: queries.append(1))
        start = perf_counter()
        results = await videos(user, db)
        elapsed = 1000 * (perf_counter() - start)
        print(f"100 synthetic recordings: {len(queries)} statements in {elapsed:.2f} ms")
        assert set(ids) & {row["id"] for row in results["items"]} == set(ids[2:97])
        assert len(queries) <= 6
        # More recent unavailable rows cannot hide older permitted recordings.
        # Every item here shares a creation timestamp, so IDs must break ties.
        extra = [uuid4() for _ in range(155)]
        new_revs = [uuid4() for _ in extra]
        await db.execute(
            t.sources.insert(),
            [
                dict(**scope, id=video, title="Synthetic overflow", kind="video", state="published")
                for video in extra
            ],
        )
        await db.execute(
            t.revisions.insert(),
            [
                dict(
                    **scope,
                    id=rev,
                    video_id=video,
                    version=1,
                    object_ref=str(rev),
                    object_version="1",
                    size=1,
                    content_digest="1" * 64,
                    duration_ms=4000,
                )
                for rev, video in zip(new_revs, extra, strict=True)
            ],
        )
        await db.execute(t.reviews.insert(), [review(0, revision_id=rev) for rev in new_revs[:131]])
        queries.clear()
        complete = await videos(user, db)
        expected = set(ids[2:97]) | set(extra[:131])
        visible = [row["id"] for row in complete["items"] if row["id"] in ids or row["id"] in extra]
        assert visible == sorted(expected, reverse=True)
        assert len(queries) <= 14

        from indexer.policy.decide import decide_many

        assert await decide_many(
            db, user, revisions, ("search", "playback"), generation, epoch
        ) == {revisions[2]}
        assert not await decide_many(db, user, revisions, ("search",), uuid4(), epoch)
        assert not await decide_many(db, user, revisions, ("search",), generation, epoch + 1)
        assert not await decide_many(
            db,
            dict(user, library_id=identity("Workshop")),
            revisions,
            ("search",),
            generation,
            epoch,
        )
        vector = np.zeros(768, dtype="<f4")
        vector[1] = 1
        await db.execute(
            t.frame_batches.insert(),
            [
                dict(
                    **scope,
                    revision_id=rev,
                    space=image_space(),
                    ordinal=0,
                    times_ms=[i * 10],
                    embeddings=vector.tobytes(),
                )
                for i, rev in enumerate(revisions)
            ],
        )
        candidates = select(t.revisions.c.id).where(t.revisions.c.id.in_(revisions))
        queries.clear()
        page = [
            (r.id, hits) async for r, hits, _, _ in scored_sources(db, user, candidates, vector)
        ]
        assert page == [(revisions[2], [(20, 1.0)])]
        assert len(queries) == 4
        await check_cue_versions(db, user, revisions[2], generation, candidates, vector)
        await db.rollback()


async def check_cue_versions(db, user, revision, generation, candidates, vector):
    scope = {k: user[k] for k in ("tenant_id", "library_id")}
    media = scope | {"revision_id": revision}
    stream, part, obs = uuid4(), uuid4(), uuid4()
    timing = {
        "start_ms": 100,
        "end_ms": 151,
        "start_pts": 100,
        "end_pts": 151,
        "continuity_id": "0",
    }
    await db.execute(
        t.streams.insert().values(
            **media, id=stream, kind="subtitle", codec="srt", tb_num=1, tb_den=1000, details={}
        )
    )
    await db.execute(
        t.partitions.insert().values(
            **media, **timing, id=part, channel="subtitle", digest="fixture", clock_ref=stream
        )
    )
    await db.execute(
        t.observations.insert().values(
            **media,
            **timing,
            id=obs,
            partition_id=part,
            stream_id=stream,
            channel="subtitle",
            text="Original",
            language="en",
            uncertainty={},
            provider_key="srt",
            provenance="fixture",
        )
    )
    await db.execute(
        t.publications.insert().values(
            **scope, generation_id=generation, partition_id=part, checks={}
        )
    )
    await db.execute(
        t.corrections.insert().values(
            **scope,
            target_ref=obs,
            expected_revision=0,
            new_revision=1,
            action="replace",
            patch={"text": "Corrected"},
            actor=identity("reviewer"),
            reason_code="fixture",
            idempotency_key=str(uuid4()),
        )
    )
    from indexer.api.routes.search import Search, _search

    measured = await _search(Search(query='count "Corrected"'), user, db)
    assert measured["measure"]["count"] == 1
    assert measured["measure"]["total_ms"] == 51
    assert measured["measure"]["clips"][0]["start_ms"] == 100
    assert (await _search(Search(query='count "Original"'), user, db))["measure"]["count"] == 0
    text = np.zeros(1024, dtype="<f4")
    text[0] = 1
    await db.execute(
        t.cue_vectors.insert().values(
            **scope, observation_id=obs, space=text_space(), version=0, embedding=(-text).tobytes()
        )
    )
    from unittest.mock import AsyncMock, patch

    from indexer.worker.stages import text as captions

    with patch.object(captions, "encode", new=AsyncMock(return_value=[text.tobytes()])) as encode:
        async for row, hits, cues, scores in scored_sources(
            db, user, candidates, vector, text=text, language="en", missing=set()
        ):
            assert row.id == revision and scores == [(100, 1.0, obs)]
            assert len(cues) == 1 and cues[0].text == "Corrected" and cues[0].version == 1
        encode.assert_awaited_once_with(["Corrected"], None)
        await db.execute(
            t.cue_vectors.update()
            .where(t.cue_vectors.c.observation_id == obs)
            .values(embedding=text.tobytes(), version=1)
        )
        for language in ("en", "ta"):
            async for row, hits, cues, scores in scored_sources(
                db, user, candidates, vector, text=text, language=language, missing=set()
            ):
                assert hits == [(20, 1.0)]
                assert scores == ([(100, 1.0, obs)] if language == "en" else [])
        assert encode.await_count == 1
