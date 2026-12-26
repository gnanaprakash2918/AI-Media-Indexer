"""Project whole-source withdrawals into the fixture's local SQL search indexes."""

from uuid import UUID

from sqlalchemy import func, select, union

from indexer.db import tables as t
from indexer.db.scope import scope, within
from indexer.db.session import settings


def targets(task, participant):
    # The local profile only supports whole-source decisions. Keep canonical
    # observations, original bytes and unrelated partitions for review.
    links = t.dependencies.c

    def linked(kind):
        return select(links.output_id).where(
            within(t.dependencies, task),
            links.input_kind == "participant",
            links.input_id == participant,
            links.output_kind == kind,
        )

    revisions = union(
        select(t.reviews.c.revision_id).where(
            within(t.reviews, task), t.reviews.c.participant_id == participant
        ),
        linked("revision"),
    )
    partitions = union(
        select(t.partitions.c.id).where(
            within(t.partitions, task), t.partitions.c.revision_id.in_(revisions)
        ),
        linked("partition"),
    )
    observations = select(t.observations.c.id).where(
        within(t.observations, task), t.observations.c.partition_id.in_(partitions)
    )
    return (
        (t.publications, t.publications.c.partition_id.in_(partitions)),
        (t.frame_batches, t.frame_batches.c.revision_id.in_(revisions)),
        (t.cue_vectors, t.cue_vectors.c.observation_id.in_(observations)),
        (t.postings, t.postings.c.observation_id.in_(observations)),
        (
            t.projections,
            t.projections.c.partition_id.in_(partitions)
            | t.projections.c.id.in_(linked("projection")),
        ),
    )


async def drain(db, task_id=None, *, batch=256):
    """Commit a bounded batch and its count together. Only an empty rescan completes it."""
    if settings.profile != "fixture" or batch < 1:
        return
    tasks, denied = t.purge_tasks.c, t.denials.c
    query = (
        select(t.purge_tasks, denied.opaque_subject_ref)
        .select_from(t.purge_tasks)
        .join(t.denials)
        .join(t.libraries, t.libraries.c.id == tasks.library_id)
        .where(
            tasks.status == "pending",
            tasks.sink == "projections",
            denied.purpose == "all",
            denied.epoch <= t.libraries.c.epoch,
        )
        .order_by(tasks.last_attempt.asc().nulls_first(), tasks.created_at, tasks.id)
        .limit(1)
        .with_for_update(skip_locked=True, of=[t.libraries, t.purge_tasks])
    )
    if task_id:
        query = query.where(tasks.id == task_id)
    task = (await db.execute(query)).mappings().first()
    if not task:
        return
    update = (
        t.purge_tasks.update()
        .where(tasks.id == task.id)
        .values(last_attempt=func.clock_timestamp())
    )
    try:
        participant = UUID(task.opaque_subject_ref)
        count = int(task.cursor)
    except ValueError:
        await db.execute(update.values(status="needs_review"))
        return
    for table, predicate in targets(task, participant):
        ids = (
            select(table.c.id)
            .where(within(table, task), predicate)
            .order_by(table.c.id)
            .limit(batch)
        )
        removed = (
            await db.scalars(
                table.delete().where(within(table, task), table.c.id.in_(ids)).returning(table.c.id)
            )
        ).all()
        if removed:
            await db.execute(update.values(cursor=str(count + len(removed))))
            return
    await db.execute(
        t.purge_receipts.insert().values(
            **scope(task),
            task_id=task.id,
            confirmed_count=count,
            completed_at=func.clock_timestamp(),
        )
    )
    await db.execute(update.values(status="complete"))
