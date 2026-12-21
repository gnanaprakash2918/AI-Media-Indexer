from sqlalchemy import exists, func, select

from indexer.api.deps import within
from indexer.db import tables as t
from indexer.telemetry import decision


@decision
async def decide(db, user, revision_id, purpose, generation, epoch):
    """Conservative whole-record permission for a fully reviewed non-personal source."""
    rows = await db.execute(
        select(t.libraries.c.epoch, t.libraries.c.active_generation_id, t.revisions.c.duration_ms)
        .select_from(t.libraries.join(t.revisions, t.libraries.c.id == t.revisions.c.library_id))
        .where(within(t.revisions, user), t.revisions.c.id == revision_id)
        .with_for_update(read=True)
    )
    current = rows.first()
    if (
        not current
        or current.epoch != epoch
        or (generation and current.active_generation_id != generation)
    ):
        return False
    r = t.reviews.c
    ranges = (
        await db.execute(
            select(t.reviews).where(
                within(t.reviews, user),
                r.revision_id == revision_id,
                r.epoch == epoch,
                r.purpose == purpose,
            )
        )
    ).all()
    return bool(ranges) and all(
        row.decision == "nonpersonal"
        and row.participant_id is None
        and row.start_ms == 0
        and row.end_ms == current.duration_ms
        for row in ranges
    )


@decision
async def owner(db, user, participant_id, purpose):
    b = t.bindings.c
    g = t.grants.c
    approved = exists(
        select(t.grants).where(
            within(t.grants, user),
            g.participant_id == participant_id,
            g.state == "active",
            g.purpose == purpose,
            g.valid_from <= func.now(),
            g.valid_to > func.now(),
            g.subject_scope == "library",
        )
    )
    denied = exists(
        select(t.denials).where(
            within(t.denials, user),
            t.denials.c.opaque_subject_ref == str(participant_id),
            t.denials.c.purpose.in_([purpose, "all"]),
        )
    )
    return bool(
        await db.scalar(
            select(
                exists(
                    select(t.bindings).where(
                        within(t.bindings, user),
                        b.principal_id == user["principal_id"],
                        b.participant_id == participant_id,
                        b.state == "verified",
                        b.verified_at <= func.now(),
                        b.expires_at > func.now(),
                        approved,
                        ~denied,
                    )
                )
            )
        )
    )
