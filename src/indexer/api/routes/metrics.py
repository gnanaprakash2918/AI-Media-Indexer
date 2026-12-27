"""Expose a fixed set of gauges from the reviewer's authorized local library."""

from typing import Literal

from fastapi import Depends
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select

from indexer.api.deps import library, require, transaction, within
from indexer.db import tables as t

from .stats import approved, stats

STATES = ("ready", "running", "paused", "retry_wait", "failed", "committed", "cancelled")


def prometheus(values):
    return "".join(
        f"# TYPE indexer_{key} gauge\nindexer_{key} {value}\n"
        for key, value in sorted(values.items())
    )


@library.get("/metrics/otel")
@library.get("/system/telemetry")
async def metrics(
    format: Literal["json", "prometheus"] = "json",
    user=Depends(require("review")),
    db=Depends(transaction),
):
    counts = await stats(None, user, db)
    values = {"index_" + key: int(value) for key, value in counts.items()}
    j = t.jobs.c
    ready = (j.state == "ready") & (j.ready_at <= func.now())
    measures = [
        func.count(j.id).filter(j.state == state).label("jobs_" + state) for state in STATES
    ]
    measures.append(
        func.count(j.id)
        .filter((j.state == "running") & (j.expiry <= func.now()))
        .label("expired_leases")
    )
    lag = func.extract("epoch", func.now() - func.min(j.ready_at).filter(ready))
    row = (
        (
            await db.execute(
                select(*measures, func.coalesce(lag, 0).label("queue_age_seconds")).where(
                    within(t.jobs, user),
                    j.epoch == user["epoch"],
                    j.revision_id.in_(select(approved(user, None).c.id)),
                )
            )
        )
        .mappings()
        .one()
    )
    values.update({key: int(value) for key, value in row.items()})
    if format == "prometheus":
        return PlainTextResponse(prometheus(values), media_type="text/plain; version=0.0.4")
    return values
