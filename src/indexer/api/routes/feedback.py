"""Local search relevance votes. Retain a channel and outcome only."""

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid5

from fastapi import Depends, Header, HTTPException
from pydantic import Field
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from indexer.api.deps import latest_revision, library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.policy.decide import decide
from indexer.search.sources import snapshot

CHANNELS = ("visual", "transcript", "combined", "tracks")
a = t.audit.c


class Vote(Contract):
    video_id: UUID
    at_ms: int = Field(ge=0, strict=True)
    channel: Literal["visual", "transcript", "combined", "tracks"]
    outcome: Literal["useful", "miss"]


@library.get("/search/feedback/stats")
async def totals(user=Depends(require("read")), db=Depends(transaction)):
    counts = {channel: {"useful": 0, "miss": 0} for channel in CHANNELS}
    rows = await db.execute(
        select(a.resource_ref, a.outcome, func.count(a.id))
        .where(
            within(t.audit, user),
            a.actor_ref == str(user["principal_id"]),
            a.action == "search.feedback",
            a.resource_ref.in_(CHANNELS),
            a.outcome.in_(("useful", "miss")),
        )
        .group_by(a.resource_ref, a.outcome)
    )
    for channel, outcome, count in rows:
        counts[channel][outcome] = count
    return counts


@library.post("/search/feedback")
async def feedback(
    body: Vote,
    idempotency_key: UUID = Header(),
    user=Depends(require("read")),
    db=Depends(transaction),
):
    generation = await snapshot(db, user)
    r, v = t.revisions.c, t.sources.c
    rev = await db.scalar(
        select(r.id)
        .join(t.sources, v.id == r.video_id)
        .where(
            latest_revision(user),
            within(t.sources, user),
            v.id == body.video_id,
            v.state == "published",
            r.duration_ms > body.at_ms,
        )
    )
    if not generation or not rev:
        raise HTTPException(404)
    for purpose in ("search", "playback"):
        if not await decide(db, user, rev, purpose, generation, user["epoch"]):
            raise HTTPException(404)
    key = uuid5(user["library_id"], f"feedback/{user['principal_id']}/{idempotency_key}")
    await db.execute(
        insert(t.audit)
        .values(
            **scope(user),
            id=key,
            actor_ref=str(user["principal_id"]),
            action="search.feedback",
            resource_ref=body.channel,
            outcome=body.outcome,
            time=datetime.now(UTC),
        )
        .on_conflict_do_nothing(index_elements=[a.id])
    )
    saved = await db.scalar(
        select(a.id).where(
            within(t.audit, user),
            a.id == key,
            a.action == "search.feedback",
            a.actor_ref == str(user["principal_id"]),
            a.resource_ref == body.channel,
            a.outcome == body.outcome,
        )
    )
    if not saved:
        raise HTTPException(409)
    return await totals(user, db)
