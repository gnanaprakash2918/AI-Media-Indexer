"""Restore only to a newly created, isolated development database."""

import argparse
import asyncio
import subprocess
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import create_async_engine

from indexer.db import tables as t
from indexer.db.session import engine

from .backup import PSQL, fixture_database


def reconcile(restored, current):
    if any(key not in current or epoch > current[key] for key, epoch in restored.items()):
        raise ValueError("Missing current denial ledger")
    return dict(current)


async def replay(restored):
    async with engine.begin() as fresh, restored.begin() as target:
        libraries = t.libraries.c
        latest = {
            row.id: row.epoch
            for row in await fresh.execute(
                select(libraries.id, libraries.epoch).with_for_update(read=True)
            )
        }
        prior = {
            row.id: row.epoch for row in await target.execute(select(libraries.id, libraries.epoch))
        }
        reconcile(prior, latest)
        denials = (await fresh.execute(select(t.denials))).mappings().all()
        for row in denials:
            if row.library_id in prior:
                await target.execute(insert(t.denials).values(**dict(row)).on_conflict_do_nothing())
        current_denials = {row.id: dict(row) for row in denials if row.library_id in prior}
        copied = {row.id: dict(row) for row in (await target.execute(select(t.denials))).mappings()}
        if current_denials != copied:
            raise ValueError("Denial replay incomplete")
        # A backup taken before a withdrawal also predates its cleanup task.
        # Keep existing progress and receipts on repeated recovery attempts.
        for denial in current_denials.values():
            if denial["purpose"] == "all":
                await target.execute(
                    insert(t.purge_tasks)
                    .values(
                        tenant_id=denial["tenant_id"],
                        library_id=denial["library_id"],
                        denial_id=denial["id"],
                        sink="projections",
                        cursor="0",
                        status="pending",
                    )
                    .on_conflict_do_nothing(
                        index_elements=["tenant_id", "library_id", "denial_id", "sink"]
                    )
                )
        for library in prior:
            await target.execute(
                t.libraries.update().where(libraries.id == library).values(epoch=latest[library])
            )
        # Restored sessions and job leases must never be reusable.
        await target.execute(t.sessions.delete())
        await target.execute(
            t.jobs.update()
            .where(t.jobs.c.state == "running")
            .values(state="paused", expiry=None, owner=None)
        )
        return await target.scalar(select(func.count()).select_from(t.revisions))


async def restore(directory: Path):
    if not (directory / "complete").is_file() or not (directory / "state.dump").is_file():
        raise PermissionError("Local complete fixture backup required")
    await asyncio.to_thread(fixture_database)
    dbname = "restore_" + uuid4().hex
    started = perf_counter()
    await asyncio.to_thread(
        subprocess.run, [*PSQL, "createdb", "-U", "indexer", dbname], check=True
    )
    with (directory / "state.dump").open("rb") as data:
        await asyncio.to_thread(
            subprocess.run,
            [
                *PSQL,
                "pg_restore",
                "-U",
                "indexer",
                "--no-owner",
                "--exit-on-error",
                "--single-transaction",
                "-d",
                dbname,
            ],
            stdin=data,
            check=True,
        )
    restored = create_async_engine(engine.url.set(database=dbname))
    try:
        count = await replay(restored)
        print(
            f"Isolated restore {dbname}, revisions {count}, elapsed {perf_counter() - started:.3f} s, gateway closed"
        )
    finally:
        await restored.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backup", type=Path, required=True)
    asyncio.run(restore(parser.parse_args().backup))
