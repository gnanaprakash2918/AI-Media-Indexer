from uuid import UUID

from sqlalchemy import exists, func, select

from indexer.db import tables as t
from indexer.db.scope import within
from indexer.telemetry import decision


@decision
async def decide_many(db, user, revisions, purposes, generation, epoch):
    """Require complete, unambiguous reviews for each purpose in one locked read."""
    required = frozenset(purposes)
    if not revisions or not required:
        return set()
    lib, rev, review = t.libraries.c, t.revisions.c, t.reviews.c
    statement = (
        select(
            rev.id,
            rev.duration_ms,
            review.purpose,
            review.decision,
            review.participant_id,
            review.start_ms,
            review.end_ms,
        )
        .select_from(
            t.libraries.join(t.revisions, lib.id == rev.library_id).join(
                t.reviews, review.revision_id == rev.id
            )
        )
        .where(
            within(t.revisions, user),
            within(t.reviews, user),
            lib.tenant_id == user["tenant_id"],
            lib.epoch == epoch,
            review.epoch == epoch,
            rev.id.in_(revisions),
            review.purpose.in_(required),
        )
        .order_by(rev.id, review.id)
        .with_for_update(read=True)
    )
    if generation is not None:
        statement = statement.where(lib.active_generation_id == generation)
    seen: dict = {}
    blocked = set()
    for row in await db.execute(statement):
        if (
            row.decision != "nonpersonal"
            or row.participant_id is not None
            or row.start_ms != 0
            or row.end_ms != row.duration_ms
        ):
            blocked.add(row.id)
        else:
            seen.setdefault(row.id, set()).add(row.purpose)
    return {key for key, found in seen.items() if key not in blocked and found == required}


async def decide(db, user, revision_id, purpose, generation, epoch):
    return bool(await decide_many(db, user, [revision_id], [purpose], generation, epoch))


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


async def approved_hits(db, user, statement, generation):
    if not generation:
        return
    # Consecutive rows often share a revision. Carry the final revision across page
    # boundaries, and only within this transaction's shared lock.
    previous = None
    allowed: set[UUID] = set()
    async with db.stream(statement) as stream:
        async for page in stream.partitions(128):
            revisions = {row.revision_id for row in page}
            allowed = (allowed & {previous}) | await decide_many(
                db, user, revisions - {previous}, ("search",), generation, user["epoch"]
            )
            previous = page[-1].revision_id
            for row in page:
                if row.revision_id in allowed:
                    yield row
