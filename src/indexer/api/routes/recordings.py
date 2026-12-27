"""Delete one owner-selected upload and its derived data in the local workspace."""

from typing import Literal
from uuid import UUID

from fastapi import Depends, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy import and_, select

from indexer.api.deps import latest_revision, library, require, scope, transaction, within
from indexer.db import tables as t
from indexer.db.session import settings
from indexer.policy.decide import decide
from indexer.policy.tracks import METHODS
from indexer.providers.local import automatic_speech, enabled, speech_enabled
from indexer.search.cues import active_edit
from indexer.storage.purge import schedule, sweep
from indexer.worker.scheduler import enqueue, event

from .jobs import resumable_jobs


def ingest_analysis():
    # These jobs read the committed rendition and only write inside a fenced
    # transaction. They cannot substitute for a rebuild or outlive deletion.
    j = t.jobs.c
    return and_(j.stage.in_(tuple(METHODS)), j.input_version.startswith("analysis/"))


class Reindex(BaseModel):
    language: Literal["und", "en", "ta", "te", "hi", "ar", "ml", "kn"] = "und"
    frames_only: bool = False
    embeddings_only: bool = False


@library.post("/videos/{video_id}/reindex", status_code=202)
async def reindex(
    video_id: UUID,
    body: Reindex,
    idempotency_key: UUID = Header(),
    user=Depends(require("review")),
    db=Depends(transaction),
):
    if settings.auth_mode != "local" or settings.object_backend != "local":
        raise HTTPException(404)
    rev = await db.scalar(
        select(t.revisions.c.id)
        .where(latest_revision(user), t.revisions.c.video_id == video_id)
        .with_for_update()
    )
    if not rev or not await decide(db, user, rev, "process", None, user["epoch"]):
        raise HTTPException(404)
    if body.frames_only and body.embeddings_only:
        raise HTTPException(422)
    if body.frames_only or body.embeddings_only:
        if not enabled() and (body.frames_only or not enabled("text_index")):
            raise HTTPException(503)
    else:
        if not speech_enabled():
            raise HTTPException(503)
        if not await db.scalar(
            select(t.streams.c.id).where(
                t.streams.c.revision_id == rev, automatic_speech(t.streams.c.codec)
            )
        ) or await db.scalar(active_edit(user, rev)):
            raise HTTPException(409)
    stage = "frames" if body.frames_only else "embeddings" if body.embeddings_only else "reindex"
    j = t.jobs.c
    # The revision lock serializes competing rebuild requests. Analysis
    # jobs can run independently and never satisfy a rebuild request.
    current = await db.execute(
        select(j.id, j.stage, j.input_version).where(
            within(t.jobs, user),
            j.epoch == user["epoch"],
            j.revision_id == rev,
            j.stage.in_(("playback", "subtitle", "transcribe", "frames", "embeddings", "reindex")),
            j.state.in_(["ready", "running", "retry_wait", "paused"]),
        )
    )
    for active in current:
        if active.stage != stage or active.input_version.partition(":")[0] != body.language:
            raise HTTPException(409, "Another indexing operation is pending for this recording")
        return {"job_id": active.id}
    job = await enqueue(
        db,
        user,
        user["epoch"],
        stage,
        body.language + ":" + str(idempotency_key),
        rev,
    )
    return {"job_id": job}


@library.get("/intake")
async def pending(user=Depends(require("review")), db=Depends(transaction)):
    if settings.auth_mode != "local":
        raise HTTPException(404)
    latest_job = (
        select(t.jobs.c.id)
        .where(
            within(t.jobs, user),
            t.jobs.c.epoch == user["epoch"],
            t.jobs.c.revision_id == t.revisions.c.id,
        )
        .order_by(t.jobs.c.created_at.desc(), t.jobs.c.id)
        .limit(1)
        .scalar_subquery()
    )
    rows = (
        await db.execute(
            select(
                t.sources.c.id,
                t.sources.c.title,
                t.sources.c.state,
                t.revisions.c.id.label("revision"),
                latest_job.label("job_id"),
                select(t.uploads.c.id)
                .where(
                    within(t.uploads, user),
                    t.uploads.c.revision_id == t.revisions.c.id,
                    t.uploads.c.kind.in_(("subtitle", "alternate_subtitle")),
                    t.uploads.c.principal_id == user["principal_id"],
                )
                .correlate(t.revisions)
                .exists()
                .label("has_captions"),
            )
            .join(t.revisions, t.revisions.c.video_id == t.sources.c.id)
            .join(t.uploads, t.uploads.c.revision_id == t.revisions.c.id)
            .where(
                within(t.sources, user),
                latest_revision(user),
                t.sources.c.state.in_(["restricted", "reviewed"]),
                t.uploads.c.kind == "media",
                t.uploads.c.principal_id == user["principal_id"],
            )
            .order_by(t.sources.c.created_at.desc(), t.sources.c.id)
            .limit(100)
        )
    ).all()
    recovery = await resumable_jobs(db, user, [row.revision for row in rows])
    return {
        "items": [
            {
                "id": row.id,
                "title": row.title,
                "state": row.state,
                "job_id": row.job_id,
                "has_captions": row.has_captions,
                "resumable": recovery.get(row.revision, []),
            }
            for row in rows
        ]
    }


@library.delete("/jobs/{job_id}", status_code=204)
async def remove_job_recording(
    job_id: UUID,
    video_id: UUID,
    expected_revision: int,
    confirm: Literal["remove_recording_and_history"],
    user=Depends(require("review", exclusive=True)),
    db=Depends(transaction),
):
    """Remove the owned source and all related jobs, never just a scheduler row."""
    if (
        settings.profile != "fixture"
        or settings.auth_mode != "local"
        or settings.object_backend != "local"
    ):
        raise HTTPException(404)
    j, r, u = t.jobs.c, t.revisions.c, t.uploads.c
    target = (
        select(j.state, j.revision)
        .join(t.revisions, r.id == j.revision_id)
        .where(
            within(t.jobs, user),
            j.id == job_id,
            j.epoch == user["epoch"],
            latest_revision(user),
            r.video_id == video_id,
            select(u.id)
            .where(
                within(t.uploads, user),
                u.revision_id == r.id,
                u.kind == "media",
                u.principal_id == user["principal_id"],
            )
            .exists(),
        )
        .with_for_update(of=t.jobs)
    )
    row = (await db.execute(target)).one_or_none()
    if row is None:
        raise HTTPException(404)
    if row.revision != expected_revision or row.state not in ("committed", "cancelled", "failed"):
        raise HTTPException(409, "Refresh the job and stop active work before removing a recording")
    await delete_recording(video_id, user, db)


@library.delete("/videos/{video_id}", status_code=204)
async def delete_recording(
    video_id: UUID, user=Depends(require("review", exclusive=True)), db=Depends(transaction)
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
    revisions = await db.scalars(
        select(t.revisions.c.id)
        .where(within(t.revisions, user), t.revisions.c.video_id == video_id)
        .with_for_update()
    )
    candidates = list(revisions)
    if len(candidates) > 1:
        raise HTTPException(409, "Multiple revisions require a full source review")
    rev = next(iter(candidates), None)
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

    from indexer.worker.stages.tracks import erase as erase_tracks

    jobs = related(t.jobs)
    # Lock even queued analyses against claim. Deleting their job rows under
    # the library lock invalidates any existing lease before publish can run.
    states = await db.execute(
        select(t.jobs.c.state, ingest_analysis()).where(t.jobs.c.id.in_(jobs)).with_for_update()
    )
    if any(
        not automatic and state in ("running", "ready", "retry_wait") for state, automatic in states
    ):
        raise HTTPException(409, "Cancel the job first")

    # An unused or cancelled sidecar can still reference its media upload,
    # including transfers created before the cleanup worker was introduced.
    parent = t.uploads.alias("parent_upload")
    parents = select(parent.c.id).where(within(parent, user), parent.c.revision_id == rev)
    u = t.uploads.c
    uploads = select(u.id).where(
        within(t.uploads, user),
        (u.revision_id == rev) | (u.revision_id.is_(None) & u.binding.in_(parents)),
    )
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
    from .masks import purge_masks

    keys.update(await purge_masks(db, user, rev))
    task = await schedule(db, scope(user), keys)
    await erase_tracks(db, user, rev)

    await erase(t.parts, t.parts.c.upload_id.in_(uploads))
    await erase(t.uploads, t.uploads.c.id.in_(uploads))
    await erase(
        t.receipts,
        t.receipts.c.work_key.in_(select(t.jobs.c.work_key).where(t.jobs.c.id.in_(jobs))),
    )
    await erase(t.attempts, t.attempts.c.job_id.in_(jobs))
    await erase(t.maps, t.maps.c.stream_id.in_(related(t.streams)))
    await erase(t.publications, t.publications.c.partition_id.in_(related(t.partitions)))
    await erase(t.cue_vectors, t.cue_vectors.c.observation_id.in_(related(t.observations)))
    await erase(t.links, t.links.c.observation_id.in_(related(t.observations)))
    await erase(
        t.corrections,
        (t.corrections.c.target_ref == rev) & (t.corrections.c.action == "event_boundaries"),
    )
    await erase(t.corrections, t.corrections.c.target_ref.in_(related(t.observations)))
    for table in (
        t.frame_batches,
        t.jobs,
        t.approvals,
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
