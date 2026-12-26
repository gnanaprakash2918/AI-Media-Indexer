"""Shared, generation-bound reads for search and evidence consumers."""

from sqlalchemy import select

from indexer.db import tables as t
from indexer.policy.decide import decide_many


async def snapshot(db, user):
    return await db.scalar(
        select(t.libraries.c.active_generation_id)
        .where(t.libraries.c.id == user["library_id"], t.libraries.c.epoch == user["epoch"])
        .with_for_update(read=True)
    )


async def reviewed_pages(db, user, statement, generation):
    """Stream sources in caller order, authorizing both search and playback."""
    async with db.stream(statement.execution_options(yield_per=128)) as stream:
        async for page in stream.partitions(128):
            allowed = await decide_many(
                db, user, [r.id for r in page], ("search", "playback"), generation, user["epoch"]
            )
            if allowed:
                yield [row for row in page if row.id in allowed]
