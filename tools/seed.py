import asyncio
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.dialects.postgresql import insert

from indexer.db import tables as t
from indexer.db.session import engine, settings


def identity(name):
    return uuid5(NAMESPACE_URL, "indexer:fixture:" + name)


async def seed():
    if settings.profile != "fixture" or settings.auth_mode != "fixture":
        raise RuntimeError("Synthetic profile required")
    async with engine.begin() as db:

        async def add(table, **values):
            await db.execute(insert(table).values(**values).on_conflict_do_nothing())

        for lib in ("Studio", "Workshop"):
            tenant = identity("tenant" + lib)
            scope = {"tenant_id": tenant, "library_id": identity(lib)}
            await add(t.tenants, id=tenant)
            await add(t.libraries, id=identity(lib), tenant_id=tenant, title=lib)
            for role in ("viewer", "reviewer", "operator", "administrator"):
                person = identity(role)
                await add(t.principals, id=person, subject_ref="fixture:" + role)
                if lib == "Studio" or role == "reviewer":
                    await add(
                        t.memberships, **scope, principal_id=person, role=role, state="active"
                    )
            if lib == "Studio":
                await add(
                    t.participants, **scope, id=identity("participant"), private_ref="synthetic"
                )
                await add(
                    t.bindings,
                    **scope,
                    id=identity("binding"),
                    principal_id=identity("viewer"),
                    participant_id=identity("participant"),
                    expires_at=datetime.now(UTC) + timedelta(days=7),
                    state="verified",
                )


if __name__ == "__main__":
    asyncio.run(seed())
