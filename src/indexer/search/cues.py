"""Cue identities shared by transcript readers, editors and rebuilds."""

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import distinct_on

from indexer.db import tables as t
from indexer.db.scope import latest_revision, within


def active_ids(actor, revision):
    o, pub, lib = t.observations.c, t.publications.c, t.libraries.c
    return (
        select(o.id)
        .join(t.publications, pub.partition_id == o.partition_id)
        .join(t.libraries, lib.active_generation_id == pub.generation_id)
        .join(t.revisions, t.revisions.c.id == o.revision_id)
        .where(
            within(t.observations, actor),
            within(t.publications, actor),
            latest_revision(actor),
            lib.id == o.library_id,
            o.revision_id == revision,
            o.channel == "subtitle",
        )
    )


def active_edit(actor, revision):
    c = t.corrections.c
    return (
        select(c.id)
        .where(within(t.corrections, actor), c.target_ref.in_(active_ids(actor, revision)))
        .limit(1)
    )


def latest_edits(user):
    """One scoped edit per target for bulk scans of the published transcript."""
    c = t.corrections.c
    return (
        select(c.target_ref, c.patch["text"].astext.label("text"), c.new_revision)
        .where(within(t.corrections, user))
        .ext(distinct_on(c.target_ref))
        .order_by(c.target_ref, c.new_revision.desc())
        .subquery("latest_edits")
    )


def projected_text():
    c, o = t.corrections.c, t.observations.c
    latest = (
        select(c.patch["text"].astext)
        .where(c.target_ref == o.id, c.library_id == o.library_id, c.tenant_id == o.tenant_id)
        .order_by(c.new_revision.desc())
        .limit(1)
        .correlate(t.observations)
    )
    return func.coalesce(latest.scalar_subquery(), o.text)


def projected_revision():
    c, o = t.corrections.c, t.observations.c
    return func.coalesce(
        select(func.max(c.new_revision))
        .where(c.target_ref == o.id, c.library_id == o.library_id, c.tenant_id == o.tenant_id)
        .correlate(t.observations)
        .scalar_subquery(),
        0,
    )


async def subtitle_rows(db, actor, generation, revisions):
    """Stream the current text of published cues for a page of approved revisions."""
    o, pub = t.observations.c, t.publications.c
    statement = (
        select(o.revision_id, o.start_ms, o.end_ms, projected_text().label("text"))
        .join(t.publications, pub.partition_id == o.partition_id)
        .where(
            within(t.observations, actor),
            within(t.publications, actor),
            pub.generation_id == generation,
            o.revision_id.in_(revisions),
            o.channel == "subtitle",
            o.end_ms > 0,
        )
        .order_by(o.revision_id, o.start_ms, o.id)
        .execution_options(yield_per=512)
    )
    async with db.stream(statement) as stream:
        async for row in stream:
            yield row
