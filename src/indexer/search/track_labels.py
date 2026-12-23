"""Read the current and original labels of a scoped track."""

from sqlalchemy import Text, cast, func, select

from indexer.db import tables as t
from indexer.db.scope import within

k = t.tracks.c
c = t.corrections.c


def latest(user, field):
    return (
        select(field)
        .where(within(t.corrections, user), c.action == "label_track", c.target_ref == k.id)
        .order_by(c.new_revision.desc())
        .limit(1)
        .correlate(t.tracks)
        .scalar_subquery()
    )


def revision(user):
    return func.coalesce(latest(user, c.new_revision), 0).label("revision")


def group_id(user):
    return func.coalesce(latest(user, c.patch["group"].astext), cast(k.id, Text)).label("group_id")


def original(user):
    return func.coalesce(latest(user, c.patch["original"].astext), k.label).label("original")
