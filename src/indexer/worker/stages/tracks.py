"""Publish anonymous observations atomically. Never persist embeddings or crops."""

import asyncio
import json
import logging
from fractions import Fraction
from uuid import uuid4

from sqlalchemy import select

from indexer.db import tables as t
from indexer.db.scope import scope, within
from indexer.db.session import engine
from indexer.domain.errors import Conflict
from indexer.media import grouping
from indexer.media.tracking import Tracker, validate_box
from indexer.policy.tracks import (
    MAIN_VOICE,
    METHODS,
    OCR_PYTHON,
    PYTHON,
    installed,
    permitted,
    voice_method,
)
from indexer.providers.local import image_space
from indexer.storage import store
from indexer.storage.local import Local
from indexer.telemetry import emit
from indexer.worker.progress import environment, measure
from indexer.worker.scheduler import commit, event, fenced, lock_library


def face_spans(data, start, end, kind="face", *, query_face=False):
    from indexer.providers.objects import category

    minimum = 0.45 if kind == "object" else 0.5 if query_face else 0.8
    tracker = Tracker(f"{kind}/{start}")
    rows: dict[str, dict] = {}
    for ms, stop, pts, num, den, cut, boxes in data:
        if not (num > 0 and den > 0 and start <= ms < stop <= end):
            raise ValueError("Invalid face time")
        # Accept in-flight rounded reports, but publish the exact source
        # tick's bucket. Never widen an approved window across its boundary.
        exact = Fraction(pts * num * 1000, den)
        bucket = exact // 1
        if not start <= bucket < stop or ms not in (bucket, round(exact)):
            raise ValueError("Invalid face time")
        ms = bucket
        samples = (
            [(category(c), validate_box(box), score) for box, score, c in boxes]
            if kind == "object"
            else [("face", validate_box(box), score) for box, score in boxes]
        )
        keys = tracker.update(ms / 1000, [(name, box) for name, box, _ in samples], cut=cut)
        for key, (name, box, score) in zip(keys, samples, strict=True):
            if key is None:
                continue
            if not minimum <= score <= 1:
                raise ValueError("Invalid detection")
            current = rows.setdefault(
                key,
                {
                    "key": key,
                    **({"label": name} if kind == "object" else {}),
                    "start_ms": ms,
                    "uncertain": False,
                    "overlap": False,
                    "detections": [],
                },
            )
            current["end_ms"] = stop
            current["detections"].append(
                {
                    "pts": pts,
                    "box": {"xyxy": box, "tb": [num, den]},
                    "score": score,
                    "class": name,
                    "status": "observed",
                }
            )
    if query_face and kind == "face":
        for row in rows.values():
            row["method"] = "scrfd-10g/buffalo_l+yunet"
    return list(rows.values())


def sound_spans(data, start, end):
    rows = []
    active: dict[str, dict] = {}
    previous = start
    for a, b, label, score in data:
        if not (
            type(a) is int
            and type(b) is int
            and previous <= a < b <= end
            and b - a <= 3000
            and isinstance(label, str)
            and label.strip()
            and len(label) <= 128
            and type(score) is float
            and 0.35 <= score <= 1
        ):
            raise ValueError("Invalid sound detection")
        previous = a
        current = active.get(label)
        if current and a < current["end_ms"] and b - current["start_ms"] <= 12000:
            current["end_ms"] = max(current["end_ms"], b)
            current["confidence"] = min(current["confidence"], score)
        else:
            active[label] = {
                "key": f"sound/{label}",
                "start_ms": a,
                "end_ms": b,
                "label": label,
                "uncertain": False,
                "confidence": score,
            }
            rows.append(active[label])
    return rows


def unpack(kind, data, start, end, *, query_face=False):
    if kind == "sound":
        return sound_spans(data, start, end)
    if kind == "ocr":
        from indexer.providers.ocr import screen_spans

        return screen_spans(data, start, end)
    if kind in ("face", "object"):
        return face_spans(data, start, end, kind, query_face=query_face)
    rows = []
    for key, a, b, overlap in data:
        if not (
            type(a) is int
            and type(b) is int
            and start <= a < b <= end
            and isinstance(key, str)
            and 0 < len(key) < 100
            and type(overlap) is bool
        ):
            raise ValueError("Invalid interval")
        rows.append(
            {
                "key": f"{start}/{key}",
                "start_ms": a,
                "end_ms": b,
                "uncertain": key.startswith("uncertain-"),
                "overlap": overlap,
            }
        )
    return rows


async def erase(db, user, rev, kind=None, *, selected=None):
    tracks = select(t.tracks.c.id).where(within(t.tracks, user), t.tracks.c.revision_id == rev)
    if kind:
        tracks = tracks.where(t.tracks.c.kind == kind)
    if selected is not None:
        if not selected or kind not in ("face", "voice"):
            raise ValueError("Expected selected face or voice tracks")
        tracks = tracks.where(t.tracks.c.id.in_(selected))
    fragments = select(t.fragments.c.id).where(
        within(t.fragments, user), t.fragments.c.track_id.in_(tracks)
    )
    await db.execute(
        t.corrections.delete().where(
            within(t.corrections, user),
            t.corrections.c.action == "track_preview",
            t.corrections.c.target_ref.in_(fragments),
        )
    )
    for table in (t.turns, t.detections):
        await db.execute(
            table.delete().where(within(table, user), table.c.fragment_id.in_(fragments))
        )
    await db.execute(t.fragments.delete().where(t.fragments.c.id.in_(fragments)))
    await db.execute(
        t.corrections.delete().where(
            within(t.corrections, user),
            t.corrections.c.action == "label_track",
            t.corrections.c.target_ref.in_(tracks),
        )
    )
    await db.execute(t.tracks.delete().where(t.tracks.c.id.in_(tracks)))


async def publish(db, job, rows, *, groups=()):
    kind = job.stage
    if not await permitted(db, job, job.revision_id, kind):
        raise Conflict
    await erase(db, job, job.revision_id, kind)
    keys = {}
    tracks = []
    fragments = []
    turns = []
    detections: list[dict] = []
    number = 0
    overlap_id = None
    last_end = -1
    for row in rows:
        a, b = row["start_ms"], row["end_ms"]
        key = row["key"]
        if key not in keys:
            track_id = keys[key] = uuid4()
            if not row["uncertain"]:
                number += 1
            tracks.append(
                dict(
                    **scope(job),
                    id=track_id,
                    revision_id=job.revision_id,
                    kind=kind,
                    session_id=job.id,
                    birth_key=key,
                    label=row.get(
                        "label", "Unassigned" if row["uncertain"] else f"{kind.title()} {number}"
                    ),
                    state="uncertain" if row["uncertain"] else "estimated",
                )
            )
        fragment = uuid4()
        fragments.append(
            dict(
                **scope(job),
                id=fragment,
                track_id=keys[key],
                start_ms=a,
                end_ms=b,
                start_pts=row.get("start_pts", a),
                end_pts=row.get("end_pts", b),
                continuity_id="rendition-" + row.get("time_base", "ms"),
                confidence=row.get("confidence", 0.0),
                method=row.get("method", METHODS[kind]),
            )
        )
        if kind in ("scene", "sound"):
            continue
        if kind in ("face", "ocr", "object"):
            detections.extend(
                dict(**scope(job), fragment_id=fragment, **d) for d in row["detections"]
            )
            fragments[-1]["confidence"] = min(d["score"] for d in row["detections"])
            continue
        if row["overlap"]:
            if a >= last_end:
                overlap_id = uuid4()
            last_end = max(last_end, b)
        turns.append(
            dict(
                **scope(job),
                fragment_id=fragment,
                language="und",
                overlap_group=overlap_id if row["overlap"] else None,
            )
        )
    for table, records in (
        (t.tracks, tracks),
        (t.fragments, fragments),
        (t.turns, turns),
        (t.detections, detections),
    ):
        for offset in range(0, len(records), 500):
            await db.execute(table.insert(), records[offset : offset + 500])
    if groups:
        await grouping.persist(db, job, {t["birth_key"]: t for t in tracks}, groups)


async def visual_anchors(db, actor, revision, start, end):
    """Read only tick lists from overlapping batches of this revision's visual index."""
    batches = t.frame_batches
    times = batches.c.times_ms
    query = select(times).where(
        within(batches, actor),
        batches.c.revision_id == revision,
        batches.c.space == image_space(),
        times[0].as_integer() < end,
        times[-1].as_integer() >= start,
    )
    return sorted({ms for batch in await db.scalars(query) for ms in batch if start <= ms < end})


async def analyze(job):
    backend = store()
    if not isinstance(backend, Local) or not installed(job.stage):
        raise ValueError("Unavailable provider")

    async def check(topic=None):
        async with engine.begin() as db:
            if topic:
                # Acquire the publication lock before a shared review lock.
                await lock_library(db, job)
            if not await db.scalar(select(t.jobs.c.id).where(fenced(job))):
                raise Conflict
            if not await permitted(db, job, job.revision_id, job.stage):
                raise ValueError("Missing track review")
            if topic:
                await event(db, job, topic, job.id)

    await check("job.analyzing")
    async with engine.begin() as db:
        r = t.renditions.c
        row = (
            await db.execute(
                select(t.renditions, t.revisions.c.duration_ms)
                .join(t.revisions, t.revisions.c.id == r.revision_id)
                .where(within(t.renditions, job), r.revision_id == job.revision_id)
            )
        ).one()
    emit("provider.start", provider=job.stage)
    if job.stage == "scene":
        from indexer.media.scenes import scan

        loop = asyncio.get_running_loop()

        def review():
            asyncio.run_coroutine_threadsafe(check(), loop).result()

        if backend.stat(row.object_ref) != (row.size, row.version):
            raise ValueError("Rendition changed")
        scenes = await asyncio.to_thread(
            scan, backend.path(row.object_ref), row.duration_ms, review, measure
        )
        await check("job.publishing")
        await commit(job, scenes, publish)
        return
    rows = []
    query_face = job.stage == "face" and grouping.face_method() == "face_query_decompose"
    provider = voice_method() if job.stage == "voice" else None
    runtime = OCR_PYTHON if job.stage == "ocr" else MAIN_VOICE if provider == "main" else PYTHON
    module = (
        "tools.local_ocr"
        if job.stage == "ocr"
        else "tools.main_voices"
        if provider == "main"
        else "tools.local_tracks"
    )
    for start in range(0, row.duration_ms, 300000):
        end = min(start + 300000, row.duration_ms)
        await check()
        if backend.stat(row.object_ref) != (row.size, row.version):
            raise ValueError("Rendition changed")
        anchors = []
        if job.stage in ("face", "object", "ocr"):
            async with engine.begin() as db:
                anchors = await visual_anchors(db, job, job.revision_id, start, end)
        proc = await asyncio.create_subprocess_exec(
            str(runtime.resolve()),
            "-m",
            module,
            job.stage,
            str(backend.path(row.object_ref)),
            str(start),
            str(end),
            *(["--query-decompose"] if query_face else []),
            *(["--wespeaker"] if provider == "wespeaker" else []),
            *(["--indexed-ticks"] if anchors else []),
            env=environment(),
            stdin=asyncio.subprocess.PIPE if anchors else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        task = asyncio.create_task(
            proc.communicate(json.dumps(anchors).encode()) if anchors else proc.communicate()
        )
        try:
            async with asyncio.timeout(900):
                while not task.done():
                    if not (await asyncio.wait([task], timeout=2))[0]:
                        await check()
                data, _ = task.result()
                if proc.returncode:
                    emit(
                        "provider.failed",
                        logging.ERROR,
                        provider=job.stage,
                        exit_code=abs(proc.returncode),
                    )
                    raise ValueError("Provider failed")
                batch = unpack(job.stage, json.loads(data), start, end, query_face=query_face)
                if provider in ("wespeaker", "main"):
                    version = "3.1" if provider == "main" else "3.0-onnx"
                    for item in batch:
                        item["method"] = f"pyannote-{version}+wespeaker-resnet34-lm"
                rows.extend(batch)
                emit(
                    "provider.batch",
                    provider=job.stage,
                    count=len(rows),
                    position=end,
                    total=row.duration_ms,
                )
                if len(rows) > 50000 or sum(len(r.get("detections", [])) for r in rows) > 100000:
                    raise ValueError("Track capacity exceeded")
        finally:
            if proc.returncode is None:
                proc.kill()
                await task
    groups = []
    if job.stage in ("face", "voice") and len(rows) > 1:
        await check("job.clustering")

        async def recheck():
            await check()
            if backend.stat(row.object_ref) != (row.size, row.version):
                raise ValueError("Rendition changed")

        try:
            groups = await grouping.compare(job.stage, backend.path(row.object_ref), rows, recheck)
        except grouping.ComparisonUnavailable as exc:
            # Detection remains useful if optional appearance comparison fails.
            grouping.unavailable(job.stage, exc)

    async def publish_grouped(db, job, results):
        await publish(db, job, results, groups=groups)

    await check("job.publishing")
    await commit(job, rows, publish_grouped)
