"""Delete one owner-selected upload and its derived data in the local workspace."""

from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy import select

from indexer.api.deps import library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.storage.purge import schedule, sweep
from indexer.worker.scheduler import event


@library.get("/intake")
async def pending(user=Depends(require("review")), db=Depends(transaction)):
    if settings.auth_mode != "local":
        raise HTTPException(404)
    rows = await db.execute(
        select(t.sources.c.id, t.sources.c.title, t.sources.c.state, t.jobs.c.id.label("job_id"))
        .join(t.revisions, t.revisions.c.video_id == t.sources.c.id)
        .join(t.uploads, t.uploads.c.revision_id == t.revisions.c.id)
        .outerjoin(t.jobs, t.jobs.c.revision_id == t.revisions.c.id)
        .where(
            within(t.sources, user),
            t.sources.c.state.in_(["restricted", "reviewed"]),
            t.uploads.c.kind == "media",
            t.uploads.c.principal_id == user["principal_id"],
        )
        .order_by(t.sources.c.created_at.desc())
        .limit(100)
    )
    return {"items": rows.mappings().all()}


@library.delete("/videos/{video_id}", status_code=204)
async def delete_recording(
    video_id: UUID, user=Depends(require("review")), db=Depends(transaction)
):
    if (
        settings.profile != "fixture"
        or settings.auth_mode != "local"
        or settings.object_backend != "local"
    ):
        raise HTTPException(404)
    epoch = await db.scalar(
        select(t.libraries.c.epoch).where(t.libraries.c.id == user["library_id"]).with_for_update()
    )
    if epoch != user["epoch"]:
        raise HTTPException(409)
    rev = await db.scalar(
        select(t.revisions.c.id)
        .where(within(t.revisions, user), t.revisions.c.video_id == video_id)
        .with_for_update()
    )
    if not rev or not await db.scalar(
        select(t.uploads.c.id).where(
            within(t.uploads, user),
            t.uploads.c.revision_id == rev,
            t.uploads.c.kind == "media",
            t.uploads.c.principal_id == user["principal_id"],
        )
    ):
        raise HTTPException(404)

    def related(table):
        return select(table.c.id).where(within(table, user), table.c.revision_id == rev)

    async def erase(table, condition):
        await db.execute(table.delete().where(within(table, user), condition))

    jobs = related(t.jobs)
    state = await db.scalar(select(t.jobs.c.state).where(t.jobs.c.id.in_(jobs)).with_for_update())
    if state in ("running", "ready", "retry_wait"):
        raise HTTPException(409, "Cancel the job first")

    uploads = related(t.uploads)
    keys = set()
    for table, where in [
        (t.parts, t.parts.c.upload_id.in_(uploads)),
        (t.uploads, t.uploads.c.id.in_(uploads)),
        (t.renditions, t.renditions.c.revision_id == rev),
        (t.revisions, t.revisions.c.id == rev),
    ]:
        keys.update(
            await db.scalars(
                select(table.c.object_ref).where(
                    within(table, user), where, table.c.object_ref.is_not(None)
                )
            )
        )
    task = await schedule(db, scope(user), keys)

    await erase(t.parts, t.parts.c.upload_id.in_(uploads))
    await erase(
        t.receipts,
        t.receipts.c.work_key.in_(select(t.jobs.c.work_key).where(t.jobs.c.id.in_(jobs))),
    )
    await erase(t.attempts, t.attempts.c.job_id.in_(jobs))
    await erase(t.maps, t.maps.c.stream_id.in_(related(t.streams)))
    await erase(t.publications, t.publications.c.partition_id.in_(related(t.partitions)))
    await erase(t.links, t.links.c.observation_id.in_(related(t.observations)))
    await erase(t.corrections, t.corrections.c.target_ref.in_(related(t.observations)))
    for table in (
        t.jobs,
        t.uploads,
        t.reviews,
        t.renditions,
        t.coverage,
        t.observations,
        t.segments,
        t.partitions,
        t.streams,
    ):
        await erase(table, table.c.revision_id == rev)
    await erase(t.revisions, t.revisions.c.id == rev)
    await erase(t.sources, t.sources.c.id == video_id)
    await event(db, user, "recording.deleted", video_id)
    await db.commit()
    await sweep(task)
