"""Explicit, reviewer-owned evaluation examples. Ordinary feedback never saves queries."""

import json
from datetime import timedelta
from typing import Annotated, Literal
from uuid import UUID, uuid4

from cryptography.fernet import InvalidToken
from fastapi import Depends, HTTPException, Query, Response
from pydantic import Field
from sqlalchemy import func, select

from indexer.api.deps import latest_revision, library, read_access, read_db, scope, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.domain.types import Contract
from indexer.policy.decide import decide_many
from indexer.search.sources import snapshot

from .saved import EVALUATION, binding, cipher

reviewer = Depends(read_access("review"))
q = t.saved_queries.c


class Label(Contract):
    query_text: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    video_id: UUID
    start_ms: int = Field(ge=0, strict=True)
    end_ms: int = Field(gt=0, strict=True)
    language: str = Field(default="und", min_length=1, max_length=40)


def private(actor):
    return (
        within(t.saved_queries, actor),
        q.principal_id == actor["principal_id"],
        q.encrypted_definition_ref.startswith(EVALUATION),
    )


async def eligible(db, actor, videos):
    generation = await snapshot(db, actor)
    if not generation or not videos:
        return {}
    r, v = t.revisions.c, t.sources.c
    rows = (
        await db.execute(
            select(r.id, r.video_id, r.duration_ms)
            .join(t.sources, v.id == r.video_id)
            .where(
                latest_revision(actor),
                within(t.sources, actor),
                v.state == "published",
                v.id.in_(videos),
            )
        )
    ).all()
    allowed = await decide_many(
        db, actor, [row.id for row in rows], ("playback", "search"), generation, actor["epoch"]
    )
    return {row.video_id: row for row in rows if row.id in allowed}


@library.post("/eval-queries", status_code=201)
async def promote(body: Label, actor=reviewer, db=read_db):
    row = (await eligible(db, actor, [body.video_id])).get(body.video_id)
    if not row:
        raise HTTPException(404)
    if not body.start_ms < body.end_ms <= row.duration_ms:
        raise HTTPException(422)
    key = uuid4()
    payload = [binding(actor, key), str(row.id), body.model_dump(mode="json")]
    encrypted = cipher().encrypt(json.dumps(payload).encode()).decode()
    await db.execute(
        t.saved_queries.insert().values(
            **scope(actor),
            id=key,
            principal_id=actor["principal_id"],
            encrypted_definition_ref=EVALUATION + encrypted,
        )
    )
    return {"id": key, **body.model_dump()}


@library.get("/eval-queries")
async def labels(actor=reviewer, db=read_db):
    box = cipher()
    rows = await db.execute(
        select(q.id, q.encrypted_definition_ref)
        .where(*private(actor))
        .order_by(q.created_at.desc(), q.id)
        .limit(100)
    )
    examples = []
    for key, value in rows:
        try:
            context, revision, data = json.loads(box.decrypt(value[len(EVALUATION) :].encode()))
            if context == binding(actor, key):
                examples.append((key, UUID(revision), Label.model_validate(data)))
        except (InvalidToken, ValueError, TypeError):
            raise HTTPException(503, "Evaluation examples unavailable") from None
    current = await eligible(db, actor, [label.video_id for _, _, label in examples])
    return {
        "items": [
            {"id": key, **label.model_dump()}
            for key, revision, label in examples
            if (row := current.get(label.video_id))
            and row.id == revision
            and label.start_ms < label.end_ms <= row.duration_ms
        ]
    }


@library.delete("/eval-queries")
async def prune_labels(
    older_than_days: Annotated[int, Query(ge=1, le=36500)],
    confirm: Literal["delete_my_older_labels"],
    actor=reviewer,
    db=read_db,
) -> dict[str, int]:
    """Forget only this reviewer's expired examples, including hidden or unreadable ones."""
    if settings.profile != "fixture" or settings.auth_mode != "local":
        raise HTTPException(404)
    result = await db.execute(
        t.saved_queries.delete().where(
            *private(actor), q.created_at < func.now() - timedelta(days=older_than_days)
        )
    )
    return {"removed": result.rowcount}


@library.delete("/eval-queries/{key}", status_code=204)
async def remove_label(key: UUID, actor=reviewer, db=read_db):
    removed = await db.scalar(
        t.saved_queries.delete().where(*private(actor), q.id == key).returning(q.id)
    )
    if not removed:
        raise HTTPException(404)
    return Response(status_code=204)
