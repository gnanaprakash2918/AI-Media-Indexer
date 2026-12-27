from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes.hierarchy import edit_edges, regroup


async def test_event_patch_is_scoped_and_keeps_adjacent_intervals(search_catalog):
    from indexer.api.routes.hierarchy import VERSION, EventEdit, hierarchy, patch_event
    from indexer.db import tables as t
    from indexer.worker.stages.index import span

    db, user, scope, generation, videos, revisions = search_catalog
    chapter, first, second = uuid4(), uuid4(), uuid4()
    for key, level, parent, start, end in (
        (chapter, "chapter", None, 0, 4000),
        (first, "event", chapter, 0, 1500),
        (second, "event", chapter, 1500, 4000),
    ):
        await db.execute(
            t.segments.insert().values(
                **scope,
                id=key,
                revision_id=revisions[0],
                level=level,
                parent_id=parent,
                segmentation_version=VERSION + "/test",
                **span(start, end),
            )
        )
    body = EventEdit(
        video_id=videos[0],
        chapter_id=chapter,
        chapter_start_ms=0,
        epoch=0,
        generation=generation,
        version=0,
        end_ms=2000,
        caption="Blue case",
        ocr_text="Gate 2",
    )
    with pytest.raises(HTTPException):
        await patch_event(first, body.model_copy(update={"end_ms": 4000}), uuid4(), user, db)
    with pytest.raises(HTTPException) as wrong_recording:
        await patch_event(first, body.model_copy(update={"video_id": uuid4()}), uuid4(), user, db)
    assert wrong_recording.value.status_code == 404
    key = uuid4()
    await patch_event(first, body, key, user, db)
    await patch_event(first, body, key, user, db)
    view = await hierarchy(videos[0], 0, user, db)
    assert view["version"] == 1
    a, b = view["events"]
    assert a["end_ms"] == b["start_ms"] == 2000
    assert a["review"] == {"caption": "Blue case", "ocr_text": "Gate 2"}
    assert not b.get("review")
    with pytest.raises(HTTPException) as conflict:
        await patch_event(first, body, uuid4(), user, db)
    assert conflict.value.status_code == 409
    clear = EventEdit(
        video_id=videos[0],
        chapter_id=chapter,
        chapter_start_ms=0,
        epoch=0,
        generation=generation,
        version=1,
        caption=None,
    )
    await patch_event(a["id"], clear, uuid4(), user, db)
    updated = await hierarchy(videos[0], 0, user, db)
    assert updated["events"][0]["review"] == {"ocr_text": "Gate 2"}


def test_boundaries_preserve_coverage_and_every_measured_frame():
    chapter = SimpleNamespace(id=uuid4(), start_ms=1000, end_ms=3000)
    source = [
        {"id": uuid4(), "start_ms": 1000, "end_ms": 2000},
        {"id": uuid4(), "start_ms": 2000, "end_ms": 3000},
    ]
    edges = edit_edges(chapter, [2000], "split", 1500)
    rows = regroup(chapter, source, edges, [1000, 1500, 1999, 2000, 2700])
    assert [(r["start_ms"], r["end_ms"], r["keyframes"]) for r in rows] == [
        (1000, 1500, [1000]),
        (1500, 2000, [1500, 1999]),
        (2000, 3000, [2000, 2700]),
    ]
    assert rows[2]["id"] == source[1]["id"]
    assert edit_edges(chapter, edges, "merge", 1500) == [2000]
    assert edit_edges(chapter, edges, "reset", None) is None
    for op, at in [
        ("split", 1000),
        ("split", 3000),
        ("split", 2000),
        ("merge", 1300),
        ("merge", 1000),
        ("merge", 3000),
        ("split", None),
        ("reset", 2500),
    ]:
        with pytest.raises(HTTPException):
            edit_edges(chapter, edges, op, at)


def test_stale_cue_edit_is_rejected_and_only_live_edits_block_transcription(
    transfer, tmp_path, monkeypatch
):
    import asyncio
    import subprocess
    from uuid import UUID

    from indexer.api.routes import recordings, uploads
    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.worker.scheduler import claim
    from indexer.worker.stages import index as stage
    from tools.seed import identity

    client, root, send = transfer
    tone = tmp_path / "tone.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=2", str(tone)], check=True
    )
    _, _, finish = send(tone.read_bytes())
    url = root + "/videos/" + finish()["video_id"]
    monkeypatch.setattr(uploads, "speech_enabled", lambda: True)
    monkeypatch.setattr(recordings, "speech_enabled", lambda: True)
    monkeypatch.setattr(stage, "recognize", lambda *args: ("en", [(100, 900, "Original", "en")]))

    def start():
        return client.post(url + "/reindex", headers={"Idempotency-Key": str(uuid4())}, json={})

    def publish(response):
        job = asyncio.run(claim("review-test", UUID(response.raise_for_status().json()["job_id"])))
        asyncio.run(stage.index(job))
        return client.get(url + "/window").raise_for_status().json()

    def correct(window):
        return client.post(
            root + "/corrections",
            json={
                "target_id": window["items"][0]["id"],
                "expected_epoch": window["epoch"],
                "expected_revision": 0,
                "action": "subtitle",
                "reason_code": "reviewed_text",
                "text": "Changed",
            },
            headers={"If-Match": '"0"', "Idempotency-Key": uuid4().hex},
        )

    old = publish(
        client.post(
            url + "/review",
            headers={"Idempotency-Key": "edit-test"},
            json={"expected_revision": 0, "decision": "reviewed_local_nonpersonal"},
        )
    )
    current = publish(start())
    old_id = UUID(old["items"][0]["id"])
    assert str(old_id) != current["items"][0]["id"]
    assert correct(old).status_code == 412

    async def historical_edit():
        # Existing installations may contain edits accepted on obsolete partitions.
        from sqlalchemy import select

        async with engine.begin() as db:
            o = t.observations.c
            scope = (
                (await db.execute(select(o.tenant_id, o.library_id).where(o.id == old_id)))
                .mappings()
                .one()
            )
            await db.execute(
                t.corrections.insert().values(
                    **scope,
                    actor=identity("reviewer"),
                    target_ref=old_id,
                    expected_revision=0,
                    new_revision=1,
                    patch={"text": "Archived", "before": "Original"},
                    action="subtitle",
                    reason_code="reviewed_text",
                    idempotency_key=uuid4().hex,
                )
            )

    asyncio.run(historical_edit())
    latest = publish(start())
    assert latest["items"][0]["text"] == "Original"
    assert correct(latest).status_code == 200
    assert client.get(url + "/window").json()["items"][0]["text"] == "Changed"
    assert start().status_code == 409
    client.delete(url).raise_for_status()
