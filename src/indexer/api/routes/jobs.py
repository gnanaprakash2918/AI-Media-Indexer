import asyncio
import json
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func, select

from indexer.api.deps import current, library, membership_rows, require, transaction, within
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.storage.purge import TOPIC
from indexer.worker.scheduler import event, j


class Action(BaseModel):
    action: Literal["pause", "resume", "retry", "cancel"]
    expected_revision: int


def summary(row):
    return {
        "id": row.id,
        "state": row.state,
        "stage": row.stage,
        "revision": row.revision,
        "attempts": row.token,
    }


@library.get("/jobs")
async def jobs(user=Depends(require("import")), db=Depends(transaction), limit: int = 20):
    rows = (
        await db.execute(
            select(t.jobs)
            .where(within(t.jobs, user), j.epoch == user["epoch"])
            .order_by(j.created_at.desc())
            .limit(min(100, max(limit, 1)))
        )
    ).all()
    return {
        "items": [summary(row) for row in rows],
        "epoch": str(user["epoch"]),
        "next_cursor": None,
    }


@library.get("/jobs/{job_id}")
async def job_info(job_id: UUID, user=Depends(require("import")), db=Depends(transaction)):
    row = (
        await db.execute(
            select(t.jobs).where(within(t.jobs, user), j.id == job_id, j.epoch == user["epoch"])
        )
    ).first()
    if not row:
        raise HTTPException(404)
    return summary(row)


@library.post("/jobs/{job_id}/actions")
async def action(
    job_id: UUID, body: Action, user=Depends(require("import")), db=Depends(transaction)
):
    allowed, state = {
        "pause": (["ready", "running", "retry_wait"], "paused"),
        "resume": (["paused"], "ready"),
        "cancel": (["ready", "paused", "running", "retry_wait", "failed"], "cancelled"),
        "retry": (["failed"], "ready"),
    }[body.action]
    row = (
        await db.execute(
            t.jobs.update()
            .where(
                within(t.jobs, user),
                j.epoch == user["epoch"],
                j.id == job_id,
                j.revision == body.expected_revision,
                j.state.in_(allowed),
            )
            .values(state=state, expiry=None, owner=None, revision=j.revision + 1)
            .returning(t.jobs)
        )
    ).first()
    if not row:
        raise HTTPException(409)
    await event(db, user, "job.progress", job_id)
    return summary(row)


@library.get("/events")
async def events(request: Request, library_id: UUID):
    async with engine.begin() as db:
        session = await current(request, db)
        if not await membership_rows(db, session.principal_id, library_id):
            raise HTTPException(404)

    async def feed():
        cursor = request.headers.get("Last-Event-ID")
        idle = 0
        while not await request.is_disconnected():
            async with engine.begin() as db:
                active = await db.scalar(
                    select(t.sessions.c.id).where(
                        t.sessions.c.id == session.id, t.sessions.c.expires_at > func.now()
                    )
                )
                memberships = await membership_rows(db, session.principal_id, library_id)
                if not active or not memberships:
                    yield "event: policy.changed\ndata: {}\n\n"
                    return
                lib = memberships[0]
                stream = select(t.outbox).where(
                    t.outbox.c.topic != TOPIC,
                    t.outbox.c.library_id == lib.id,
                    t.outbox.c.tenant_id == lib.tenant_id,
                )
                if lib.role not in ("reviewer", "operator"):
                    stream = stream.where(t.outbox.c.topic == "policy.changed")
                rows = (await db.execute(stream.order_by(t.outbox.c.seq.desc()).limit(100))).all()
            messages = []
            for row in rows:
                if str(row.id) == cursor:
                    break
                messages.append(row)
            else:
                if cursor and rows:
                    yield "event: snapshot.required\ndata: {}\n\n"
                    messages = list(rows[:1])
            for row in reversed(messages):
                cursor = str(row.id)
                if row.payload["epoch"] == str(lib.epoch):
                    yield f"id: {cursor}\nevent: {row.topic}\ndata: {json.dumps(row.payload)}\n\n"
            if idle % 15 == 0:
                yield ": heartbeat\n\n"
            idle += 1
            await asyncio.sleep(1)

    return StreamingResponse(feed(), media_type="text/event-stream")
