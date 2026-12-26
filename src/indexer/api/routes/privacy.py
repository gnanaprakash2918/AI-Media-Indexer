from fastapi import Depends, Header, HTTPException
from sqlalchemy import func, select

from indexer.api.deps import library, read_access, read_db, require, scope, transaction, within
from indexer.db import tables as t
from indexer.worker.scheduler import close_attempts, event


async def participant(db, user):
    b = t.bindings.c
    return await db.scalar(
        select(b.participant_id).where(
            within(t.bindings, user),
            b.principal_id == user["principal_id"],
            b.state == "verified",
            b.verified_at <= func.now(),
            b.expires_at > func.now(),
        )
    )


async def full_withdrawal(db, user, who):
    # A purpose-specific restriction must not suppress a later withdrawal of all grants.
    return await db.scalar(
        select(t.denials.c.id).where(
            within(t.denials, user),
            t.denials.c.opaque_subject_ref == str(who),
            t.denials.c.purpose == "all",
        )
    )


@library.get("/me/permissions")
async def permissions(user=Depends(require("read")), db=Depends(transaction)):
    who = await participant(db, user)
    denial = await full_withdrawal(db, user, who) if who else None
    status = None
    if denial:
        status = await db.scalar(
            select(t.purge_tasks.c.status).where(
                within(t.purge_tasks, user),
                t.purge_tasks.c.denial_id == denial,
                t.purge_tasks.c.sink == "projections",
            )
        )
    return {
        "bound": bool(who),
        "withdrawn": bool(denial),
        "projection_purge": status,
        "epoch": str(user["epoch"]),
    }


withdrawer = Depends(read_access("read", exclusive=True))


@library.post("/withdrawals")
async def withdraw(
    idempotency_key: str = Header(min_length=1),
    user=withdrawer,
    db=read_db,
):
    lib = t.libraries.c
    epoch = await db.scalar(select(lib.epoch).where(lib.id == user["library_id"]).with_for_update())
    who = await participant(db, user)
    if not who:
        raise HTTPException(404)
    prior = await full_withdrawal(db, user, who)
    if prior:
        return {"id": prior, "state": "restricted"}
    epoch += 1
    await db.execute(t.libraries.update().where(lib.id == user["library_id"]).values(epoch=epoch))
    denial = await db.scalar(
        t.denials.insert()
        .values(**scope(user), opaque_subject_ref=str(who), purpose="all", epoch=epoch)
        .returning(t.denials.c.id)
    )
    await db.execute(
        t.invalidations.insert().values(**scope(user), epoch=epoch, resource_ref=denial)
    )
    await db.execute(
        t.jobs.update()
        .where(
            within(t.jobs, user), t.jobs.c.state.in_(["ready", "retry_wait", "paused", "running"])
        )
        .values(state="cancelled", expiry=None, owner=None, revision=t.jobs.c.revision + 1)
    )
    await close_attempts(db, user, "cancelled")
    await db.execute(
        t.grants.update()
        .where(within(t.grants, user), t.grants.c.participant_id == who)
        .values(state="withdrawn")
    )
    await db.execute(
        t.purge_tasks.insert().values(
            **scope(user), denial_id=denial, sink="projections", cursor="0", status="pending"
        )
    )
    await event(db, {**user, "epoch": epoch}, "policy.changed", denial)
    return {"id": denial, "state": "restricted"}
