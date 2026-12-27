"""Short-lived local grants for text and insights. No media bytes or cached artifacts."""

import csv
import html
import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy import func, select

from indexer.api.deps import library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.domain.types import Contract
from indexer.policy.tracks import permitted
from indexer.search.cues import projected_revision, projected_text
from indexer.search.sources import snapshot
from indexer.search.track_queries import recordings
from indexer.worker.scheduler import digest

from .insights import video_insights

TextFormat = Literal["srt", "vtt", "csv", "json", "txt"]
Format = Literal[TextFormat, "insights"]
LIMIT = 10000
MAX_BYTES = 8 * 1024 * 1024


class FormatChoice(Contract):
    format: Format


class Approval(Contract):
    decision: Literal["reviewed_local_nonpersonal"]


def timestamp(ms, sep="."):
    s, frac = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02}{sep}{frac:03}"


def safe_field(text):
    return (
        "'" + text
        if text.lstrip().startswith(("+", "-", "=", "@")) or text.startswith(("\t", "\r", "\n"))
        else text
    )


def render(cues, fmt: TextFormat):
    if fmt == "json":
        return json.dumps(
            {"cues": [dict(c) for c in cues]}, default=str, ensure_ascii=False, indent=2
        )
    if fmt == "csv":
        output = io.StringIO(newline="")
        writer = csv.writer(output, quoting=csv.QUOTE_ALL)
        writer.writerow(["start_ms", "end_ms", "language", "text", "cue_id", "version"])
        for cue in cues:
            writer.writerow(
                [
                    cue["start_ms"],
                    cue["end_ms"],
                    safe_field(cue["language"] or "und"),
                    safe_field(cue["text"]),
                    cue["id"],
                    cue["version"],
                ]
            )
        return output.getvalue()
    lines = ["WEBVTT", ""] if fmt == "vtt" else []
    for i, cue in enumerate(cues, 1):
        sep = "," if fmt == "srt" else "."
        start, end = timestamp(cue["start_ms"], sep), timestamp(cue["end_ms"], sep)
        text = " ".join(cue["text"].splitlines())
        if fmt == "txt":
            lines.append(f"[{start} – {end}] {text}")
        else:
            lines.extend([str(i), f"{start} --> {end}", html.escape(text, quote=False), ""])
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Material:
    manifest: str
    count: int
    start_ms: int
    end_ms: int
    content: str


async def material(db, user, video_id, fmt: Format, *, delivery=False) -> Material:
    generation = await snapshot(db, user)
    source = None
    for kind in ("face", "voice"):
        source = (
            await db.execute(recordings(user, kind).where(t.sources.c.id == video_id))
        ).first()
        if source:
            break
    if not generation or not source or not await permitted(db, user, source.id):
        raise HTTPException(404)
    if fmt == "insights":
        report = await video_insights(video_id, user=user, db=db)
        if report.revision_id != source.id or report.generation != generation:
            raise HTTPException(409)
        if not report.observations:
            raise HTTPException(404)
        data = report.model_dump_json()
        if len(data.encode()) > MAX_BYTES:
            raise HTTPException(413)
        return Material(report.snapshot, len(report.observations), 0, report.duration_ms, data)
    o, p = t.observations.c, t.publications.c
    cues = (
        (
            await db.execute(
                select(
                    o.id,
                    o.start_ms,
                    o.end_ms,
                    o.language,
                    projected_text().label("text"),
                    projected_revision().label("version"),
                )
                .join(t.publications, p.partition_id == o.partition_id)
                .where(
                    within(t.observations, user),
                    within(t.publications, user),
                    o.revision_id == source.id,
                    p.generation_id == generation,
                    o.channel == "subtitle",
                )
                .order_by(o.start_ms, o.id)
                .limit(LIMIT + 1)
            )
        )
        .mappings()
        .all()
    )
    if not cues:
        raise HTTPException(404)
    if len(cues) > LIMIT or sum(len(row.text.encode()) for row in cues) > MAX_BYTES:
        raise HTTPException(413)
    if any(not 0 <= row.start_ms < row.end_ms <= source.duration_ms for row in cues):
        raise HTTPException(409)
    return Material(
        digest([source.id, fmt, user["epoch"], [dict(row) for row in cues]]),
        len(cues),
        cues[0].start_ms,
        max(c.end_ms for c in cues),
        render(cues, fmt) if delivery else "",
    )


async def record(db, user, item, action):
    await db.execute(
        t.audit.insert().values(
            **scope(user),
            actor_ref=str(user["principal_id"]),
            resource_ref=str(item),
            action=action,
            outcome="success",
            time=datetime.now(UTC),
        )
    )


@library.post("/videos/{video_id}/exports", status_code=201)
async def preview(
    video_id: UUID, body: FormatChoice, user=Depends(require("review")), db=Depends(transaction)
):
    data = await material(db, user, video_id, body.format)
    until = datetime.now(UTC) + timedelta(minutes=5)
    item = await db.scalar(
        t.exports.insert()
        .values(
            **scope(user),
            principal_id=user["principal_id"],
            purpose=body.format,
            epoch=user["epoch"],
            state="preview",
            manifest_ref=data.manifest,
            expires_at=until,
        )
        .returning(t.exports.c.id)
    )
    insights = body.format == "insights"
    await record(db, user, item, "insights.preview" if insights else "transcript.preview")
    return {
        "id": item,
        "expires_at": until,
        "count": data.count,
        "start_ms": data.start_ms,
        "end_ms": data.end_ms,
        **({"snapshot": data.manifest} if insights else {}),
    }


@library.post("/videos/{video_id}/exports/{export_id}/download")
async def download(
    video_id: UUID,
    export_id: UUID,
    body: Approval,
    user=Depends(require("review")),
    db=Depends(transaction),
):
    e = t.exports.c
    grant = (
        await db.execute(
            select(t.exports)
            .where(
                within(t.exports, user),
                e.id == export_id,
                e.epoch == user["epoch"],
                e.state == "preview",
                e.principal_id == user["principal_id"],
                e.expires_at > func.clock_timestamp(),
            )
            .with_for_update()
        )
    ).first()
    if not grant:
        raise HTTPException(404)
    data = await material(db, user, video_id, grant.purpose, delivery=True)
    if grant.manifest_ref != data.manifest:
        raise HTTPException(409)
    if not await db.scalar(
        t.exports.update()
        .where(e.id == grant.id, within(t.exports, user), e.expires_at > func.clock_timestamp())
        .values(state="delivered")
        .returning(e.id)
    ):
        raise HTTPException(404)
    insights = grant.purpose == "insights"
    await record(db, user, grant.id, "insights.download" if insights else "transcript.download")
    filename = "video-insights.json" if insights else f"transcript.{grant.purpose}"
    return {"filename": filename, "content": data.content}


@library.get("/audit-logs")
async def audit(user=Depends(require("review")), db=Depends(transaction)):
    a = t.audit.c
    items = await db.execute(
        select(a.id, a.action, a.time, a.outcome)
        .where(
            within(t.audit, user),
            a.actor_ref == str(user["principal_id"]),
            a.action.in_(
                (
                    "transcript.preview",
                    "transcript.download",
                    "region.preview",
                    "region.download",
                    "insights.preview",
                    "insights.download",
                )
            ),
        )
        .order_by(a.time.desc(), a.id)
        .limit(30)
    )
    return {"items": items.mappings().all()}
