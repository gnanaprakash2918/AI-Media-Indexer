import asyncio
import json
from datetime import timedelta
from itertools import pairwise
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import Text, func, literal_column, select, true

from indexer.api.deps import (
    current,
    library,
    membership_rows,
    read_access,
    read_db,
    request_engine,
    require,
    transaction,
    within,
)
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.providers.local import image_space
from indexer.search.coverage import clip_count
from indexer.storage.purge import TOPIC
from indexer.telemetry import emit
from indexer.worker.scheduler import close_attempts, event, j

STEPS = (
    "job.preparing",
    "job.analyzing",
    "job.saving",
    "job.clustering",
    "job.embedding",
    "job.frames",
    "job.clips",
    "job.timeline",
    "job.publishing",
)
# Keep this JSON key literal so prepared queries match outbox_resource_seq.
resource = t.outbox.c.payload[literal_column("'resource'")].astext


class Action(BaseModel):
    action: Literal["pause", "resume", "retry", "cancel"]
    expected_revision: int


def recording_access(user):
    # Only the local reviewer sees filenames and recording associations.
    return settings.auth_mode == "local" and user.get("role") == "reviewer"


def interrupted():
    return (j.state == "running") & (j.expiry <= func.now())


async def resumable_jobs(db, user, revisions):
    """Find recoverable stages for one page of authorized recordings."""
    if not revisions or not recording_access(user):
        return {}
    # Rank before filtering so a successful rebuild supersedes an older failure.
    # Mask jobs follow independent selections, even on the same revision.
    rank = func.row_number().over(
        partition_by=(j.revision_id, j.stage), order_by=(j.created_at.desc(), j.id)
    )
    page = (
        select(
            j.revision_id,
            j.id,
            j.stage,
            j.state,
            j.revision,
            interrupted().label("expired"),
            rank.label("run"),
        )
        .where(within(t.jobs, user), j.epoch == user["epoch"], j.revision_id.in_(revisions))
        .subquery()
    )
    p = page.c
    rows = await db.execute(
        select(page)
        .where(
            (p.state == "paused")
            | p.expired
            | ((p.state == "failed") & ((p.run == 1) | (p.stage == "mask")))
        )
        .order_by(p.stage, p.id)
    )
    result: dict = {}
    for row in rows:
        result.setdefault(row.revision_id, []).append(
            {
                "id": row.id,
                "stage": row.stage,
                "revision": row.revision,
                "state": "interrupted" if row.expired else row.state,
            }
        )
    return result


def listing(user):
    query = select(t.jobs, interrupted().label("interrupted")).where(
        within(t.jobs, user), j.epoch == user["epoch"]
    )
    if recording_access(user):
        attempt = (
            within(t.outbox, user),
            resource == func.cast(j.id, Text),
            t.outbox.c.created_at >= t.attempts.c.started_at,
        )
        latest = (
            select(t.outbox.c.topic)
            .where(*attempt, t.outbox.c.topic.in_(STEPS))
            .order_by(t.outbox.c.seq.desc())
            .limit(1)
            .correlate(t.jobs, t.attempts)
            .scalar_subquery()
        )
        query = (
            query.outerjoin(t.revisions, t.revisions.c.id == j.revision_id)
            .outerjoin(t.sources, t.sources.c.id == t.revisions.c.video_id)
            .outerjoin(
                t.receipts, (t.receipts.c.work_key == j.work_key) & (t.receipts.c.batch_no == 0)
            )
            .outerjoin(t.attempts, (t.attempts.c.job_id == j.id) & (t.attempts.c.token == j.token))
            .add_columns(
                t.sources.c.title,
                t.revisions.c.video_id,
                t.revisions.c.duration_ms,
                t.revisions.c.size,
                t.attempts.c.started_at,
                t.receipts.c.row_count,
                latest.label("step"),
                select(t.outbox.c.payload["measurement"])
                .where(*attempt, t.outbox.c.topic == "job.measured")
                .order_by(t.outbox.c.seq.desc())
                .limit(1)
                .correlate(t.jobs, t.attempts)
                .scalar_subquery()
                .label("measurement"),
                select(func.sum(func.jsonb_array_length(t.frame_batches.c.times_ms)))
                .where(
                    within(t.frame_batches, user),
                    t.frame_batches.c.revision_id == j.revision_id,
                    t.frame_batches.c.space == image_space(),
                )
                .correlate(t.jobs)
                .scalar_subquery()
                .label("frame_count"),
                clip_count(user, j.revision_id).label("clip_count"),
            )
        )
    return query


def summary(row):
    return {
        "id": row.id,
        "state": row.state,
        "interrupted": bool(getattr(row, "interrupted", False)),
        "stage": row.stage,
        "revision": row.revision,
        "attempts": row.token,
        "created_at": row.created_at,
        "started_at": getattr(row, "started_at", None),
        "finished_at": row.ready_at if row.state in ("committed", "failed") else None,
        "video_id": getattr(row, "video_id", None),
        "title": getattr(row, "title", None),
        "duration_ms": getattr(row, "duration_ms", None),
        "size": getattr(row, "size", None),
        "frame_count": getattr(row, "frame_count", None),
        "clip_count": getattr(row, "clip_count", None),
        "cue_count": getattr(row, "row_count", None),
        "step": getattr(row, "step", None),
        "measurement": getattr(row, "measurement", None) if row.state == "running" else None,
    }


async def add_timings(db, user, rows):
    """Read the selected run's stage boundaries in one pass, outside queue polling."""
    finished = {
        str(row["id"]): row
        for row in rows
        if row["started_at"] and row["finished_at"] and row["finished_at"] >= row["started_at"]
    }
    if not finished:
        return
    retried = [row["id"] for row in finished.values() if row["attempts"] > 1]
    first = {}
    if retried:
        a = t.attempts.c
        starts = await db.execute(
            select(a.job_id, a.started_at).where(
                within(t.attempts, user), a.job_id.in_(retried), a.token == 1
            )
        )
        first = dict(starts.all())
    o = t.outbox.c
    events = await db.execute(
        select(resource, o.topic, o.created_at)
        .where(
            within(t.outbox, user),
            resource.in_(list(finished)),
            o.payload["epoch"].astext == str(user["epoch"]),
            o.topic.in_(STEPS),
        )
        .order_by(o.seq)
    )
    markers: dict[str, list] = {key: [] for key in finished}
    for key, topic, at in events:
        row = finished[key]
        if row["started_at"] <= at <= row["finished_at"]:
            markers[key].append((topic, at))
    for key, row in finished.items():
        start = row["started_at"]
        claimed = first.get(row["id"]) if row["attempts"] > 1 else start
        timing: dict = {"queue_ms": None, "previous_ms": None, "steps": []}
        row["timing"] = timing
        if claimed and row["created_at"] <= claimed <= start:
            timing["queue_ms"] = (claimed - row["created_at"]) // timedelta(milliseconds=1)
            timing["previous_ms"] = (start - claimed) // timedelta(milliseconds=1)
        if not markers[key]:
            continue
        # Round offsets once so all rows add up to the measured attempt time.
        boundaries = [("setup", start), *markers[key], ("end", row["finished_at"])]
        previous = 0
        for (step, _), (_, end) in pairwise(boundaries):
            elapsed = (end - start) // timedelta(milliseconds=1)
            if elapsed < previous:
                timing["steps"] = []
                break
            timing["steps"].append({"step": step, "duration_ms": elapsed - previous})
            previous = elapsed


job_reader = Depends(read_access("import"))


@library.get("/jobs")
async def jobs(
    user=job_reader,
    db=read_db,
    limit: int = 20,
    by_video: bool = False,
    offset: int = 0,
    video_id: UUID | None = None,
):
    count, start = min(100, max(limit, 1)), max(0, offset)
    query = listing(user)
    if video_id is not None:
        if not recording_access(user):
            raise HTTPException(403)
        query = query.where(t.revisions.c.video_id == video_id)
    grouped = by_video and recording_access(user)
    if grouped:
        # Page recording IDs first. Limiting individual jobs can cut the core
        # off its analyses or make a partially loaded recording look finished.
        key = func.coalesce(t.revisions.c.video_id, j.id)
        page = (
            select(key.label("recording"), func.count().over().label("total"))
            .select_from(t.jobs)
            .outerjoin(t.revisions, t.revisions.c.id == j.revision_id)
            .where(
                within(t.jobs, user),
                j.epoch == user["epoch"],
                t.revisions.c.video_id == video_id if video_id is not None else true(),
            )
            .group_by(key)
            .order_by(func.max(j.created_at).desc(), key)
            .offset(start)
            .limit(count)
            .subquery()
        )
        query = query.join(page, page.c.recording == key).add_columns(page.c.total)
    else:
        query = query.offset(start).limit(count + 1)
    rows = (await db.execute(query.order_by(j.created_at.desc(), j.id))).all()
    more = bool(rows and rows[0].total > start + count) if grouped else len(rows) > count
    return {
        "items": [summary(row) for row in (rows if grouped else rows[:count])],
        "epoch": str(user["epoch"]),
        "next_cursor": start + count if more else None,
        "by_video": grouped,
    }


@library.get("/jobs/{job_id}")
async def job_info(job_id: UUID, user=job_reader, db=read_db):
    row = (await db.execute(listing(user).where(j.id == job_id))).first()
    if not row:
        raise HTTPException(404)
    result = summary(row)
    if (
        row.state in ("ready", "running", "paused", "retry_wait")
        and result["video_id"]
        and row.stage in ("subtitle", "transcribe", "playback")
    ):
        from indexer.worker.scheduler import CPU_STAGES

        r = t.reviews.c
        result["planned"] = list(
            await db.scalars(
                select(r.purpose)
                .where(
                    within(t.reviews, user),
                    r.revision_id == row.revision_id,
                    r.epoch == user["epoch"],
                    r.decision == "nonpersonal",
                    r.purpose.in_(CPU_STAGES),
                )
                .distinct()
                .order_by(r.purpose)
            )
        )
    if result["video_id"]:
        related = (
            await db.execute(
                listing(user)
                .where(t.revisions.c.video_id == result["video_id"], j.id != job_id)
                .order_by(j.created_at.desc(), j.id)
            )
        ).all()
        result["other_stages"] = []
        if row.state == "committed" and row.stage in ("subtitle", "transcribe", "playback"):
            result["analyses"] = []
        for stage in related:
            if stage.revision_id == row.revision_id and row.input_version == "analysis/" + str(
                stage.id
            ):
                result["parent_job_id"] = stage.id
            child = (
                "analyses" in result
                and stage.revision_id == row.revision_id
                and stage.input_version == "analysis/" + str(row.id)
            )
            result["analyses" if child else "other_stages"].append(summary(stage))
        await add_timings(db, user, [result, *result.get("analyses", [])])
    return result


@library.post("/jobs/{job_id}/actions")
async def action(
    job_id: UUID,
    body: Action,
    user=Depends(require("import", exclusive=True)),
    db=Depends(transaction),
):
    allowed, state = {
        "pause": (["ready", "running", "retry_wait"], "paused"),
        "resume": (["paused"], "ready"),
        "cancel": (["ready", "paused", "running", "retry_wait", "failed"], "cancelled"),
        "retry": (["failed"], "ready"),
    }[body.action]
    eligible = j.state.in_(allowed)
    if body.action == "resume":
        # Recheck the lease in the update. A live heartbeat or a new claim wins
        # over a stale Resume button, even if the worker recovered moments ago.
        eligible = eligible | interrupted()
    row = (
        await db.execute(
            t.jobs.update()
            .where(
                within(t.jobs, user),
                j.epoch == user["epoch"],
                j.id == job_id,
                j.revision == body.expected_revision,
                eligible,
            )
            .values(state=state, expiry=None, owner=None, revision=j.revision + 1)
            .returning(t.jobs)
        )
    ).first()
    if not row:
        raise HTTPException(409)
    if state in ("paused", "cancelled"):
        await close_attempts(db, user, state, job_id)
    elif body.action == "resume":
        await db.execute(
            t.attempts.update()
            .where(
                within(t.attempts, user),
                t.attempts.c.job_id == job_id,
                t.attempts.c.token == row.token,
                t.attempts.c.outcome == "running",
            )
            .values(outcome="expired")
        )
    await event(db, user, "job.progress", job_id)
    emit("job.control", job_id=job_id, stage=row.stage, action=body.action)
    return summary(row)


@library.get("/events")
async def events(request: Request, library_id: UUID):
    # Return the connection between polls, including while the client reads.
    database = request_engine(request)
    async with database.begin() as db:
        session = await current(request, db)
        initial = await membership_rows(db, session.principal_id, library_id)
        if not initial:
            raise HTTPException(404)

    async def snapshot(cursor):
        async with database.begin() as db:
            active = await db.scalar(
                select(t.sessions.c.id).where(
                    t.sessions.c.id == session.id, t.sessions.c.expires_at > func.now()
                )
            )
            memberships = await membership_rows(db, session.principal_id, library_id)
            if not active or not memberships:
                return None
            lib = memberships[0]
            if lib.role != initial[0].role or lib.epoch != initial[0].epoch:
                return None
            # Private events, samples and expired epochs must not consume the replay window.
            stream = select(t.outbox.c.id, t.outbox.c.topic, t.outbox.c.payload).where(
                t.outbox.c.topic.not_in([TOPIC, "job.measured"]),
                t.outbox.c.library_id == lib.id,
                t.outbox.c.tenant_id == lib.tenant_id,
                t.outbox.c.payload["epoch"].astext == str(lib.epoch),
            )
            if lib.role not in ("reviewer", "operator"):
                stream = stream.where(t.outbox.c.topic == "policy.changed")
            if cursor:
                # Include the cursor row so the replay loop can distinguish an
                # idle feed from an expired window. Resolve it only within the
                # same visible stream. Unknown IDs use the normal reset path.
                try:
                    key = UUID(cursor)
                except ValueError:
                    pass
                else:
                    prior = (
                        stream.with_only_columns(t.outbox.c.seq)
                        .where(t.outbox.c.id == key)
                        .correlate(None)
                        .scalar_subquery()
                    )
                    stream = stream.where(t.outbox.c.seq >= func.coalesce(prior, 0))
            return (await db.execute(stream.order_by(t.outbox.c.seq.desc()).limit(100))).all()

    async def feed():
        cursor = request.headers.get("Last-Event-ID")
        idle = 0
        while not await request.is_disconnected():
            rows = await snapshot(cursor)
            if rows is None:
                yield "event: policy.changed\ndata: {}\n\n"
                return
            messages = []
            for row in rows:
                if str(row.id) == cursor:
                    break
                messages.append(row)
            else:
                if cursor:
                    cursor = str(rows[0].id) if rows else ""
                    yield f"id:{cursor}\nevent: snapshot.required\ndata: {{}}\n\n"
                    messages = []
            for row in reversed(messages):
                cursor = str(row.id)
                yield f"id: {cursor}\nevent: {row.topic}\ndata: {json.dumps(row.payload)}\n\n"
            if idle % 15 == 0:
                yield ": heartbeat\n\n"
            idle += 1
            await asyncio.sleep(1)

    return StreamingResponse(feed(), media_type="text/event-stream")
