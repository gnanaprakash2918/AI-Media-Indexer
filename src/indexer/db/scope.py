"""Tenant, library and immutable source selection for reads and writes."""

from sqlalchemy import select

from indexer.db import tables as t


def scope(user):
    return {key: user[key] for key in ("tenant_id", "library_id")}


def within(table, user):
    return (table.c.tenant_id == user["tenant_id"]) & (table.c.library_id == user["library_id"])


def latest_revision(user):
    """A video-scoped link must resolve to one revision across retrieval and playback.

    A newer unapproved upload hides older evidence. The caller must still
    check current purpose permissions for the selected revision.
    """
    current = t.revisions.c
    other = t.revisions.alias("newer")
    newer = (
        select(other.c.id)
        .where(
            within(other, user),
            other.c.video_id == current.video_id,
            other.c.version > current.version,
        )
        .correlate(t.revisions)
        .exists()
    )
    return within(t.revisions, user) & ~newer
