"""Save explicit search definitions without results or transcripts."""

import json
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from cryptography.fernet import Fernet, InvalidToken
from fastapi import Depends, HTTPException, Response
from pydantic import Field
from sqlalchemy import select

from indexer.api.deps import library, require, scope, transaction, within
from indexer.db.session import settings
from indexer.db.tables import saved_queries
from indexer.domain.types import Contract
from indexer.search.parse import parse_subtitles

q = saved_queries.c
EVALUATION = "evaluation-v1:"


class Definition(Contract):
    query: str = Field(min_length=1, max_length=4096)
    language: str = Field(default="", max_length=40)
    mode: Literal["fast", "accurate", "exhaustive"] = "fast"
    rerank: bool = Field(default=True, strict=True)
    video_id: UUID | None = None
    transcript_only: bool = False


def cipher():
    if settings.profile != "fixture":
        raise HTTPException(404)
    try:
        return Fernet(Path(".local/query.key").read_bytes())
    except (ValueError, OSError):
        raise HTTPException(503, "Saved searches unavailable") from None


def binding(actor, key):
    return [str(actor[name]) for name in ("tenant_id", "library_id", "principal_id", "epoch")] + [
        str(key)
    ]


@library.post("/saved-searches")
async def save(body: Definition, actor=Depends(require("read")), db=Depends(transaction)):
    try:
        if parse_subtitles(body.query).kind == "unsupported":
            raise ValueError
    except ValueError:
        raise HTTPException(422) from None
    key = uuid4()
    value = body.model_dump(mode="json")
    encrypted = cipher().encrypt(json.dumps([binding(actor, key), value]).encode())
    await db.execute(
        saved_queries.insert().values(
            **scope(actor),
            id=key,
            principal_id=actor["principal_id"],
            encrypted_definition_ref=encrypted.decode(),
        )
    )
    return {"id": key, **value}


@library.get("/saved-searches")
async def saved(actor=Depends(require("read")), db=Depends(transaction)):
    box = cipher()
    rows = await db.execute(
        select(saved_queries)
        .where(
            within(saved_queries, actor),
            q.principal_id == actor["principal_id"],
            ~q.encrypted_definition_ref.startswith(EVALUATION),
        )
        .order_by(q.created_at.desc())
        .limit(100)
    )
    items = []
    for row in rows:
        try:
            context, value = json.loads(box.decrypt(row.encrypted_definition_ref.encode()))
            if context == binding(actor, row.id):
                items.append({"id": row.id, **Definition.model_validate(value).model_dump()})
        except (InvalidToken, ValueError, TypeError):
            raise HTTPException(503, "Saved searches unavailable") from None
    return {"items": items}


@library.delete("/saved-searches/{key}", status_code=204)
async def remove(key: UUID, actor=Depends(require("read")), db=Depends(transaction)):
    if settings.profile != "fixture":
        raise HTTPException(404)
    match = await db.scalar(
        saved_queries.delete()
        .where(
            within(saved_queries, actor),
            q.principal_id == actor["principal_id"],
            q.id == key,
            ~q.encrypted_definition_ref.startswith(EVALUATION),
        )
        .returning(q.id)
    )
    if not match:
        raise HTTPException(404)
    return Response(status_code=204)
