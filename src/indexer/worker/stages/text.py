from sqlalchemy.dialects.postgresql import insert

from indexer.db import tables as t
from indexer.db.scope import scope
from indexer.providers.local import rank, text_space
from indexer.telemetry import tracked


@tracked
async def encode(texts, check):
    from indexer.worker.progress import measure

    results: list[bytes] = []
    for offset in range(0, len(texts), 8):
        await check()
        batch = [text[:350] for text in texts[offset : offset + 8]]
        matrix = await rank(
            {"channel": "subtitle", "operation": "text_vectors", "samples": batch},
            batch,
        )
        results.extend(vector.tobytes() for vector in matrix)
        measure("embeddings", len(results), len(results), len(texts))
    return results


@tracked
async def save(db, actor, ids, versions, embeddings):
    if not embeddings:
        return
    space = text_space()
    stmt = insert(t.cue_vectors)
    await db.execute(
        stmt.on_conflict_do_update(
            index_elements=["tenant_id", "library_id", "observation_id", "space"],
            set_={"embedding": stmt.excluded.embedding, "version": stmt.excluded.version},
        ),
        [
            {
                **scope(actor),
                "observation_id": oid,
                "version": version,
                "space": space,
                "embedding": vector,
            }
            for oid, version, vector in zip(ids, versions, embeddings, strict=True)
        ],
    )
