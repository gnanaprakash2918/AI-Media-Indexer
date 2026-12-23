"""Cue identities shared by transcript readers, editors and rebuilds."""

from sqlalchemy import select

from indexer.api.deps import latest_revision, within
from indexer.db import tables as t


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
