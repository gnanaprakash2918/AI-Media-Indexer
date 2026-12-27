"""Regression checks for work repeated per encoder batch or subtitle."""

import asyncio
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event

from indexer.db import tables as t
from indexer.db.session import engine, service_engine
from indexer.worker.stages import index


def test_near_tied_frames_share_slots_across_events_before_page_cutoff():
    from indexer.api.routes.similar import explained_frames, frame_candidates
    from indexer.search.moments import combine

    # Three very similar samples of the first scene outrank two returns.
    frames = [(0, 0.195), (4000, 0.194), (8000, 0.193), (12000, 0.192), (16000, 0.191)]
    frames += [(20000, 0.175), (24000, 0.102)]
    edges = [12000, 16000, 20000, 24000]
    expected = [0, 12000, 16000, 4000, 8000, 20000, 24000]
    sources = [("v", "Film", 26000, [], frames, [])]
    fused = combine(sources, divisions={"v": edges}, limit=None)
    assert [h["matches"]["frame"]["at"] for h in fused] == expected
    assert [h["matches"]["frame"]["score"] for h in fused] == [dict(frames)[t] for t in expected]
    for n in range(1, len(frames) + 1):
        raw = frame_candidates("v", "Film", 26000, frames, limit=n, edges=edges)
        shown = explained_frames(raw, limit=n)
        assert [h["start_ms"] for h in shown] == expected[:n]
        assert [h["explanation"]["score"] for h in shown] == [dict(frames)[t] for t in expected[:n]]


def test_small_page_stops_scanning_a_flat_recording_once_every_event_has_a_slot():
    from indexer.api.routes.similar import frame_candidates

    def long_scene():
        for at in (0, 1000, 5000, 9000):
            yield at, 0.2
        pytest.fail("Scanned beyond the top four even though no new event could appear")

    rows = frame_candidates("v", "Film", 600000, long_scene(), limit=4, edges=[1000])
    assert [h["start_ms"] for h in rows] == [0, 1000, 5000, 9000]


def test_near_tie_margin_is_bounded_and_groups_are_per_recording():
    from indexer.api.routes.similar import explained_frames, frame_candidates
    from indexer.search.moments import combine

    for repeat, alternate, order in [
        (0.9, 0.89, ["a", "a", "b"]),  # absolute cap
        (0.05, 0.048, ["a", "a", "b"]),  # relative cap
        (0.2, 0.199, ["a", "b", "a"]),
        (0.2, 0.2, ["a", "b", "a"]),
    ]:
        sources = [
            ("a", "A", 9000, [], [(0, repeat + 0.01), (5000, repeat)], []),
            ("b", "B", 9000, [], [(0, alternate)], []),
        ]
        raw = [h for v, t, d, _, hits, _ in sources for h in frame_candidates(v, t, d, hits)]
        assert [h["video_id"] for h in explained_frames(raw)] == order
        assert [h["video_id"] for h in combine(sources)] == order


def test_search_never_loads_vision_for_text_queries(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from indexer.providers import onnx

    loaded = []
    monkeypatch.setattr(onnx, "session", lambda path: loaded.append(path.name))
    monkeypatch.setattr(onnx, "tokens", lambda *args: {"input_ids": [[1]], "owners": [0]})
    model = onnx.Siglip(tmp_path)
    model.question_encoder = (None, SimpleNamespace(run=lambda *_: [np.ones((1, 768))]))
    assert model.questions(["synthetic"]).shape == (1, 768)
    assert not loaded


@pytest.mark.parametrize("invalidate", ["lease", "review"])
def test_worker_reuses_connection_but_checks_every_batch(transfer, monkeypatch, invalidate):
    from indexer.domain.errors import Conflict
    from indexer.worker import __main__ as worker

    client, root, send = transfer
    _, _, finish = send(Path(".local/fixtures/lantern.mp4").read_bytes())
    url = root + "/videos/" + finish()["video_id"]
    response = client.post(
        url + "/review",
        json={"expected_revision": 0, "decision": "reviewed_local_nonpersonal"},
        headers={"Idempotency-Key": "batch-checks"},
    ).raise_for_status()
    job_id = UUID(response.json()["job_id"])

    async def exercise():
        database = service_engine(pool_size=1)
        checkouts = []
        denied = False
        event.listen(database.sync_engine, "checkout", lambda conn, *_: checkouts.append(conn))
        job = await worker.claim("batch-test", job_id, database=database)

        async def batches(texts, path, duration, progress, cuts, vectors):
            nonlocal denied
            checkouts.clear()
            for _ in range(6):
                await progress()
                assert database.pool.checkedout() == 0
            # Change authority from an independent transaction between batches.
            async with engine.begin() as db:
                if invalidate == "lease":
                    await db.execute(
                        t.jobs.update().where(t.jobs.c.id == job_id).values(state="paused")
                    )
                else:
                    await db.execute(
                        t.reviews.update()
                        .where(
                            t.reviews.c.revision_id == job.revision_id,
                            t.reviews.c.purpose == "process",
                        )
                        .values(decision="unavailable")
                    )
            with pytest.raises(Conflict):
                await progress()
            denied = True
            raise Conflict

        monkeypatch.setattr(index, "encode_features", batches)
        try:
            await worker.execute(job, database=database)
            assert denied
            assert len(checkouts) == 7 and len(set(checkouts)) == 1
            assert database.pool.checkedout() == 0
        finally:
            await database.dispose()
            # A missing review leaves the attempt running until lease expiry.
            async with engine.begin() as db:
                await db.execute(
                    t.jobs.update().where(t.jobs.c.id == job_id).values(state="cancelled")
                )

    try:
        asyncio.run(exercise())
    finally:
        client.delete(url).raise_for_status()


async def add_cues(catalog, count):
    db, user, scope, generation, _, revisions = catalog
    source = dict(scope, revision_id=revisions[0])
    stream, partition = uuid4(), uuid4()
    await db.execute(
        t.streams.insert().values(
            **source, id=stream, kind="subtitle", codec="srt", tb_num=1, tb_den=1000, details={}
        )
    )
    await db.execute(
        t.partitions.insert().values(
            **source,
            **index.span(0, 4000),
            id=partition,
            channel="subtitle",
            digest="fixture",
            clock_ref=stream,
        )
    )
    await db.execute(
        t.publications.insert().values(
            **scope, generation_id=generation, partition_id=partition, checks={}
        )
    )
    rows = [(i % 4000, i % 4000 + 1, f"original number {i}") for i in range(count)]
    ids = await index.save_cues(db, source, rows, partition, stream, "srt", "en", True)
    await db.execute(
        t.corrections.insert(),
        [
            dict(
                **scope,
                target_ref=oid,
                expected_revision=version - 1,
                new_revision=version,
                action="subtitle",
                patch={"text": text},
                actor=user["principal_id"],
                reason_code="fixture",
                idempotency_key=uuid4().hex,
            )
            for oid in ids[::100]
            for version, text in enumerate(("obsolete", "Revised 100%_done"), 1)
        ],
    )
    return ids


async def test_bulk_search_reads_latest_edits_once(search_catalog):
    from indexer.api.routes.search import Search, transcript_matches
    from indexer.api.routes.similar import score_cues
    from indexer.search.parse import parse_subtitles

    db, user, _, generation, _, revisions = search_catalog
    ids = await add_cues(search_catalog, 257)
    await db.execute(
        t.observations.update().where(t.observations.c.id == ids[9]).values(text="மீரா 100xAdone")
    )
    queries = []

    def observe(conn, cursor, statement, *args):
        if "FROM observations" in statement:
            queries.append(statement)

    event.listen(db.sync_connection, "before_cursor_execute", observe)
    for query, expected in [
        ("revised", ids[::100]),
        ('"revised"', []),
        ('"மீரா"', [ids[9]]),
        ('"100%_done"', ids[::100]),
        ("obsolete", []),
        ('"original number 0"', []),
        ("NUMBER 17", ids[17:18] + ids[170:180]),
        ("17 number", [ids[17]]),
    ]:
        result = await transcript_matches(Search(query=query), user, db, parse_subtitles(query))
        assert [hit["id"] for hit in result["items"]] == expected
        assert [hit["id"] for hit in result["citations"]] == expected
        assert all(hit["edited"] == (hit["id"] in ids[::100]) for hit in result["items"])
    cues, scores = await score_cues(db, user, revisions[:1], generation, None, None, None, set())
    assert not scores
    assert [c.id for c in cues[revisions[0]]] == ids
    assert [(c.text, c.version) for c in cues[revisions[0]][::100]] == [
        ("Revised 100%_done", 2)
    ] * 3
    assert len(queries) == 9
    assert all(sql.count("FROM corrections") == 1 for sql in queries)
    assert "cue_vectors" not in queries[-1]


def test_profile_separates_memory_and_checks_every_replay():
    import tracemalloc

    from tools.profile import measure

    tracing = []

    def workload():
        tracing.append(tracemalloc.is_tracing())
        return [{"id": 1, "score": 0.875}]

    result = measure(workload, 3)
    assert tracing == [False] * 4 + [True]
    assert len(result["milliseconds"]) == 3
    assert result["peak_python_bytes"] > 0
    assert result["output_bytes"] > 0
    assert len(result["sha256"]) == 64
    for changed in (1, 4):
        outcomes = iter([[i == changed] for i in range(5)])
        with pytest.raises(ValueError, match="changed"):
            measure(outcomes.__next__, 3)
        assert not tracemalloc.is_tracing()


def test_flamegraph_filters_imports_and_preserves_shared_stack_counts():
    from xml.etree import ElementTree

    from tools.flamegraph import render, summarize
    from tools.release import allowed

    stacks = summarize(
        [
            "main (private);import (private) 100",
            (
                "main (private);replay (tools/profile.py);workloads.<locals>.chapters (tools/profile.py);"
                "samples (indexer/media/boundaries.py) 17"
            ),
            "main (private);replay (tools\\profile.py);workloads.<locals>.chapters (private) 3",
        ]
    )
    assert stacks[()] == stacks[("chapters",)] == 20
    assert stacks["chapters", "samples"] == 17
    svg = render(stacks, stacks)
    assert "private" not in svg and "85.0%" in svg
    assert ElementTree.fromstring(svg).findtext("{*}desc")
    assert allowed("docs/performance.svg")
    with pytest.raises(ValueError, match="replay"):
        summarize(["main (private) 1"])
