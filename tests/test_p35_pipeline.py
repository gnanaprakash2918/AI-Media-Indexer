"""Regression checks for work repeated per encoder batch or subtitle."""

import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event

from indexer.db import tables as t
from indexer.db.session import engine, service_engine
from indexer.worker.stages import index


def test_local_assembly_writes_directly_to_reserved_stage(tmp_path, monkeypatch):
    from indexer.api.routes import uploads
    from indexer.storage.base import new_key
    from indexer.storage.local import Local

    storage = Local(tmp_path)
    monkeypatch.setattr(uploads, "store", lambda: storage)
    monkeypatch.setattr(uploads, "TemporaryFile", lambda: pytest.fail("extra scratch copy"))
    parts = []
    for data in (b"first", b"second"):
        key = new_key()
        storage.path(key).parent.mkdir(exist_ok=True)
        storage.path(key).write_bytes(data)
        size, version = storage.stat(key)
        parts.append(
            SimpleNamespace(
                object_ref=key, version=version, size=size, digest=hashlib.sha256(data).hexdigest()
            )
        )
    stage, target = new_key(), new_key("source")
    key, version, digest = uploads.assemble(parts, 11, stage, target)
    assert key == target and not storage.exists(stage)
    assert storage.read_range(key, 0, 11, version) == b"firstsecond"
    assert digest == hashlib.sha256(b"firstsecond").hexdigest()
    parts[1].digest = "0" * 64
    target = new_key("source")
    with pytest.raises(ValueError, match="Part changed"):
        uploads.assemble(parts, 11, stage, target)
    assert not storage.exists(target)
    assert not storage.exists(stage)
    assert all(storage.exists(p.object_ref) for p in parts)


def test_local_inspection_and_indexing_use_verified_source_in_place(tmp_path, monkeypatch):
    from indexer.db.session import settings
    from indexer.media import intake
    from indexer.storage.local import Local

    monkeypatch.setattr(settings, "object_backend", "local")
    monkeypatch.setattr(settings, "media_root", tmp_path)
    store = Local(tmp_path)
    key = "source/" + uuid4().hex
    source = store.path(key)
    source.parent.mkdir()
    source.write_bytes(b"synthetic")
    size, version = store.stat(key)
    rev = SimpleNamespace(
        size=size,
        object_version=version,
        object_ref=key,
        duration_ms=900,
        content_digest=hashlib.sha256(b"synthetic").hexdigest(),
    )
    seen = []

    def probe(path):
        seen.append(path)
        return {"streams": [{"codec_type": "video"}], "duration_ms": 900}

    def preview(path, target, info):
        seen.append(path)
        return True, False

    monkeypatch.setattr(intake, "probe", probe)
    monkeypatch.setattr(index, "preview", preview)
    assert intake.inspect_upload(rev)["duration_ms"] == 900
    index.prepare(rev, None, "en", lambda _: None, lambda _: ("key", 1, "version"))
    assert seen == [source, source, source]
    seen.clear()
    digest = rev.content_digest
    rev.content_digest = "0" * 64
    with pytest.raises(ValueError, match="Changed media"):
        intake.inspect_upload(rev)
    assert not seen
    rev.content_digest = digest

    def change(path, target, info):
        source.write_bytes(b"changed during preview")
        return True, False

    monkeypatch.setattr(index, "preview", change)
    with pytest.raises(ValueError):
        index.prepare(rev, None, "en", lambda _: None, lambda _: pytest.fail("published"))
    with pytest.raises(ValueError):
        intake.inspect_upload(rev)
    assert seen == [source]


def test_remote_inspection_keeps_versioned_copy_and_digest(monkeypatch):
    from indexer.media import intake

    data = b"x" * (4 * 1024**2 + 1)
    rev = SimpleNamespace(
        size=len(data),
        object_ref="opaque",
        object_version="v1",
        content_digest=hashlib.sha256(data).hexdigest(),
    )
    reads = []

    def read(key, start, end, version):
        assert key == "opaque" and version == "v1"
        reads.append((start, end))
        return data[start:end]

    paths = []

    def probe(path):
        paths.append(path)
        assert path.read_bytes() == data
        return {"streams": [{"codec_type": "audio"}], "duration_ms": 3000}

    monkeypatch.setattr(intake, "store", lambda: SimpleNamespace(read_range=read))
    monkeypatch.setattr(intake, "probe", probe)
    assert intake.inspect_upload(rev)["duration_ms"] == 3000
    assert reads == [(0, len(data) - 1), (len(data) - 1, len(data))]
    assert not paths[0].exists()
    rev.content_digest = "0" * 64
    with pytest.raises(ValueError, match="Changed media"):
        intake.inspect_upload(rev)
    assert len(paths) == 1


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
        reads = []

        def observe(conn, cursor, statement, *args):
            if "FROM renditions" in statement:
                reads.append(statement)

        event.listen(database.sync_engine, "before_cursor_execute", observe)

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
            assert not reads  # Initial publication has no previous preview to load.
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


async def test_rebuild_and_sequence_read_current_text_and_version(search_catalog):
    from indexer.search.coverage import active_cues, coverage
    from indexer.search.cues import subtitle_rows

    db, user, scope, generation, videos, revisions = search_catalog
    ids = await add_cues(search_catalog, 257)
    queries = []

    def observe(conn, cursor, statement, *args):
        if "FROM observations" in statement:
            queries.append(statement)

    event.listen(db.sync_connection, "before_cursor_execute", observe)
    current = list(await db.execute(active_cues(user, revisions[0])))
    sequence = [row async for row in subtitle_rows(db, user, generation, revisions[:1])]
    counts = await coverage(db, user, revisions[0])
    assert counts["cue_count"] == 257 and counts["embedded_cues"] == 0
    assert [row.id for row in current] == ids
    assert [row.text for row in current] == [row.text for row in sequence]
    assert [(row.text, row.version) for row in current[::100]] == [("Revised 100%_done", 2)] * 3
    assert current[1].version == 0 and current[1].text == "original number 1"
    assert len(queries) == 3
    for sql in (queries[0], queries[2]):
        assert sql.count("FROM corrections") == 1
        assert "LATERAL" in sql
    assert "CASE WHEN" in queries[1]
    # A newer, still unreviewed upload must hide the older transcript.
    await db.execute(
        t.revisions.insert().values(
            **scope,
            id=uuid4(),
            video_id=videos[0],
            version=2,
            object_ref=uuid4().hex,
            object_version="2",
            size=1,
            content_digest="0" * 64,
            duration_ms=4000,
        )
    )
    assert not (await db.execute(active_cues(user, revisions[0]))).all()
    assert (await coverage(db, user, revisions[0]))["cue_count"] == 0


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
