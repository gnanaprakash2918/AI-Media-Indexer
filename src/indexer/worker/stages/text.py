from itertools import batched

from sqlalchemy.dialects.postgresql import insert

from indexer.db import tables as t
from indexer.db.scope import scope
from indexer.providers.local import rank, text_space
from indexer.providers.onnx import unit
from indexer.telemetry import tracked


def passages(text):
    """Respect the local encoder's input budget without losing the end of a cue."""
    if len(text) <= 350:
        yield text, True
        return
    text = text.strip()
    if not text:
        raise ValueError("Empty cue")
    start = 0
    while start < len(text):
        end = min(start + 350, len(text))
        if end < len(text):
            space = text.rfind(" ", start + 280, end)
            if space >= 0:
                end = space
        part = text[start:end]
        if part.strip():
            yield part, end == len(text)
        if end == len(text):
            return
        # Shared context for names and phrases straddling a window boundary.
        start = end - 40


@tracked
async def encode(texts, check):
    from indexer.worker.progress import measure

    # Deduplicate only within this authorized call. Each occurrence still
    # receives its own observation ID, clock, version and stored projection.
    unique = list(dict.fromkeys(texts))
    parts = ((text, part, last) for text in unique for part, last in passages(text))
    vectors: dict[str, bytes] = {}
    pooled = None
    for batch in batched(parts, 8):
        await check()
        inputs = [part for _, part, _ in batch]
        matrix = await rank(
            {"channel": "subtitle", "operation": "text_vectors", "samples": inputs},
            inputs,
        )
        for (text, _, last), vector in zip(batch, matrix, strict=True):
            if not last:
                pooled = vector.copy() if pooled is None else pooled + vector
            else:
                if pooled is not None:
                    vector = unit([pooled + vector], 1, 1024)[0]
                    pooled = None
                vectors[text] = vector.astype("<f4", copy=False).tobytes()
        measure("embeddings", len(vectors), len(vectors), len(unique))
    return [vectors[text] for text in texts]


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
