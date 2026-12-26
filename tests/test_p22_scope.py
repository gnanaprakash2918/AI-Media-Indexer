"""Synthetic scope and query-count regression for large libraries."""

from time import perf_counter
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import event, select

from indexer.api.routes.search import videos
from indexer.api.routes.similar import scored_sources
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.providers.local import image_space, text_space
from tools.seed import identity, seed


async def test_visual_batch_validates_one_page_at_a_time(search_catalog, monkeypatch):
    from indexer.api.routes import similar

    db, user, scope, _, _, revisions = search_catalog
    revisions = sorted(revisions[:3])
    rng = np.random.default_rng(662)
    space = image_space()
    rows = []
    for i in range(35):
        count = i % 16 + 1
        vectors = rng.standard_normal((count, 768), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        rows.append(
            dict(
                **scope,
                revision_id=revisions[i // 12],
                ordinal=i % 12,
                times_ms=[(i % 12) * 20 + j for j in range(count)],
                space=space,
                embeddings=vectors.tobytes(),
            )
        )
    await db.execute(t.frame_batches.insert(), rows[::-1])
    unpack = similar.unpack
    sizes = []

    def counted(raw, count):
        sizes.append(count)
        return unpack(raw, count)

    monkeypatch.setattr(similar, "unpack", counted)
    query = rng.standard_normal((768, 2), dtype=np.float32)
    query /= np.linalg.norm(query, axis=0, keepdims=True)
    for question in (query[:, 0].copy(), query[:, :1].copy(), query):
        expected = {rev: [] for rev in revisions}
        for row in rows:
            times = row["times_ms"]
            scores = unpack(row["embeddings"], len(times)) @ question
            expected[row["revision_id"]].extend(zip(times, scores.tolist(), strict=True))
        sizes.clear()
        actual = await similar.visual_batch(db, user, revisions[::-1], question)
        assert list(actual) == revisions
        assert actual == expected
        assert sizes == [36, 100, 36, 100, 6]
    assert not await similar.visual_batch(db, dict(user, library_id=uuid4()), revisions, query)
    await db.execute(
        t.frame_batches.update()
        .where(t.frame_batches.c.revision_id == revisions[-1], t.frame_batches.c.ordinal == 10)
        .values(embeddings=bytes(len(rows[-1]["embeddings"])))
    )
    with pytest.raises(ValueError, match="Invalid frame embedding"):
        await similar.visual_batch(db, user, revisions, query)


async def test_visual_batch_rejects_misaligned_rows_before_joining():
    from contextlib import asynccontextmanager

    from indexer.api.routes.similar import visual_batch

    revisions = [uuid4(), uuid4()]
    vector = np.zeros(768, dtype="<f4")
    vector[0] = 1
    raw = vector.tobytes() * 2

    class Corrupt:
        @asynccontextmanager
        async def stream(self, query):
            yield self

        async def partitions(self, size):
            # Concatenation alone would produce two valid unit vectors.
            yield [(revisions[0], [0], raw[:4]), (revisions[1], [0], raw[4:])]

    scope = {"tenant_id": uuid4(), "library_id": uuid4()}
    with pytest.raises(ValueError, match="Invalid frame batch"):
        await visual_batch(Corrupt(), scope, revisions, vector)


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
        from indexer.media.boundaries import hierarchy

        for rev in revisions[:3]:
            await db.execute(
                t.segments.insert(),
                [dict(**scope, **segment) for segment in hierarchy(rev, 4000, [], [], "clock")],
            )
        outlines = {}
        queries.clear()
        rows = [
            r.video
            async for r, *_ in scored_sources(
                db,
                user,
                candidates.add_columns(t.revisions.c.video_id.label("video")),
                vector,
                outlines=outlines,
            )
        ]
        assert rows == list(outlines) == [ids[2]]
        assert outlines[ids[2]].at(20).end == 4000
        assert len(queries) == 6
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


def test_exhaustive_transcript_ranks_late_cue_before_limiting(transfer, monkeypatch):
    import asyncio
    from pathlib import Path
    from uuid import UUID

    from indexer.search import rerank
    from indexer.worker.scheduler import claim
    from indexer.worker.stages.index import index

    client, root, send = transfer
    _, uid, complete = send(Path(".local/fixtures/lantern.mp4").read_bytes())
    cues = "".join(
        f"{i + 1}\n00:00:{i // 10:02},{i % 10}00 --> 00:00:{i // 10:02},{i % 10}90\nlantern {i}\n\n"
        for i in range(101)
    )
    _, sid, finish = send(cues.encode(), uid)
    finish()
    video = complete(sid)["video_id"]
    url = root + "/videos/" + video
    approved = (
        client.post(
            url + "/review",
            json={"expected_revision": 0, "decision": "reviewed_local_nonpersonal"},
            headers={"Idempotency-Key": "scan"},
        )
        .raise_for_status()
        .json()
    )
    job = asyncio.run(claim("test", UUID(approved["job_id"])))
    asyncio.run(index(job))
    seen = []

    async def score(query, rows, language):
        assert 0 < len(rows) <= rerank.window_size()
        seen.extend(row["excerpt"] for row in rows)
        return {i: 10 if row["excerpt"] == "lantern 100" else -10 for i, row in enumerate(rows)}

    monkeypatch.setattr(rerank, "cross_scores", score)
    body = {
        "query": "lantern",
        "filters": {"channels": ["subtitle"], "video_ids": [video]},
        "limit": 20,
    }
    search = root + "/search"
    fast = client.post(search, json=body).raise_for_status().json()
    assert len(seen) == 20 and fast["items"][0]["excerpt"] == "lantern 0"
    seen.clear()
    body["mode"] = "exhaustive"
    result = client.post(search, json=body).raise_for_status().json()
    assert seen == [f"lantern {i}" for i in range(101)]
    assert len(result["items"]) == 20
    assert result["coverage"]["matching_cues"] == 101
    assert result["items"][0]["excerpt"] == "lantern 100"
    assert result["items"][0]["explanation"]["rerank"]["prior"] == 101
    assert [hit["id"] for hit in result["items"]] == [c["id"] for c in result["citations"]]
    assert result["items"][1]["excerpt"] == "lantern 0"
    assert client.post(search, json=dict(body, filters={})).status_code == 422
    client.delete(url).raise_for_status()
