"""On-demand insights over the current authorized recording and corrected cue text."""

import asyncio
from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy import select

from indexer.api.deps import library, require, transaction
from indexer.db import tables as t
from indexer.graph.insights import Observation, Oversized, VideoReport, analyze
from indexer.policy.tracks import approved_purposes
from indexer.search.coverage import active_cues
from indexer.search.track_queries import fragments, recordings
from indexer.worker.scheduler import digest

from .hierarchy import visible_source

ROW_LIMIT = 20000
BYTE_LIMIT = 2 * 1024 * 1024


async def collect(db, user, video_id, source, start, end):
    rows: list[Observation] = []
    size = 0

    async def read(statement, kind):
        nonlocal size
        async with db.stream(statement.limit(ROW_LIMIT - len(rows) + 1)) as stream:
            async for row in stream.mappings():
                size += len(row["text"].encode())
                if len(rows) >= ROW_LIMIT or size > BYTE_LIMIT:
                    raise Oversized
                if not 0 <= row["start_ms"] < row["end_ms"] <= source.duration_ms:
                    raise HTTPException(409, "The recording timeline has changed")
                rows.append(Observation(kind=kind, **row))

    o = t.observations.c
    await read(
        active_cues(user, source.id)
        .add_columns(o.start_ms, o.end_ms, o.language)
        .where(o.start_ms < end, o.end_ms > start),
        "subtitle",
    )
    # A playback grant alone cannot reveal tracks. Apply the same current
    # media ownership, stream, purpose and commit checks as track search.
    if user["role"] == "reviewer":
        permissions = await approved_purposes(db, user, [source.id])
        k, f = t.tracks.c, t.fragments.c
        for kind in ("voice", "face", "sound", "object", "ocr", "scene"):
            if kind not in permissions.get(source.id, ()):
                continue
            eligible = recordings(user, kind).where(t.sources.c.id == video_id).subquery()
            statement = (
                fragments(user, kind, [k.state != "uncertain"])
                .where(
                    k.revision_id == source.id,
                    k.revision_id.in_(select(eligible.c.id)),
                    f.start_ms < end,
                    f.end_ms > start,
                )
                .with_only_columns(
                    f.id,
                    f.track_id,
                    f.start_ms,
                    f.end_ms,
                    f.confidence,
                    k.label.label("text"),
                    maintain_column_froms=True,
                )
                .order_by(f.start_ms, f.id)
            )
            await read(statement, kind)
    rows.sort(key=lambda row: (row.start_ms, row.end_ms, row.kind, row.id))
    return rows


@library.get("/videos/{video_id}/insights", response_model=VideoReport)
async def video_insights(
    video_id: UUID,
    start_ms: int = 0,
    end_ms: int | None = None,
    user=Depends(require("read")),
    db=Depends(transaction),
) -> VideoReport:
    source, generation = await visible_source(video_id, user, db)
    end = source.duration_ms if end_ms is None else end_ms
    if not 0 <= start_ms < end <= source.duration_ms:
        raise HTTPException(422, "Choose a range inside the current recording")

    def build(rows):
        result = analyze(rows, start_ms, end)
        # Bind export review to exactly what the player displayed, including
        # corrections, track visibility, coverage and derived groups.
        snapshot = digest(
            [
                "insights",
                user["epoch"],
                video_id,
                source.id,
                generation,
                source.duration_ms,
                start_ms,
                end,
                result.model_dump_json(),
            ]
        )
        return VideoReport(
            snapshot=snapshot,
            video_id=video_id,
            revision_id=source.id,
            generation=generation,
            start_ms=start_ms,
            end_ms=end,
            duration_ms=source.duration_ms,
            observations=result.observations,
            groups=result.groups,
            sections=result.sections,
            limited_suggestions=result.limited_suggestions,
        )

    try:
        rows = await collect(db, user, video_id, source, start_ms, end)
        return await asyncio.to_thread(build, rows)
    except Oversized:
        raise HTTPException(413, "Choose a shorter range for this recording") from None
