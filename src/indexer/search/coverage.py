"""Count only evidence that the current generation can actually retrieve."""

from sqlalchemy import func, null, select, true

from indexer.db import tables as t
from indexer.db.scope import within
from indexer.providers import clips
from indexer.providers.local import automatic_speech, image_space, text_space
from indexer.search.cues import active_ids


def clip_count(actor, revision):
    """Zero means a video needs indexing. Audio and disabled clip search have no count."""
    space = clips.active_space()
    if not space:
        return null()
    media, batch = t.renditions.c, t.frame_batches.c
    return (
        select(func.coalesce(func.sum(func.jsonb_array_length(batch.times_ms)), 0))
        .select_from(t.renditions)
        .outerjoin(
            t.frame_batches,
            (batch.revision_id == media.revision_id)
            & within(t.frame_batches, actor)
            & (batch.space == space),
        )
        .where(
            within(t.renditions, actor), media.revision_id == revision, media.mime == "video/mp4"
        )
        .group_by(media.id)
        .scalar_subquery()
    )


def active_cues(actor, revision):
    o = t.observations.c
    c = t.corrections.c
    edits = (
        select(c.new_revision, c.patch["text"].astext.label("text"))
        .where(within(t.corrections, actor), c.target_ref == o.id)
        .order_by(c.new_revision.desc())
        .limit(1)
        .correlate(t.observations)
        .lateral()
    )
    return (
        active_ids(actor, revision)
        .outerjoin(edits, true())
        .add_columns(
            func.coalesce(edits.c.new_revision, 0).label("version"),
            func.coalesce(edits.c.text, o.text).label("text"),
        )
        .order_by(o.start_ms, o.id)
    )


async def coverage(db, actor, revision):
    cues = active_cues(actor, revision).order_by(None).subquery()
    vectors = t.cue_vectors.c
    total, saved = (
        await db.execute(
            select(func.count(), func.count(vectors.observation_id))
            .select_from(cues)
            .outerjoin(
                t.cue_vectors,
                (vectors.observation_id == cues.c.id)
                & (vectors.version == cues.c.version)
                & within(t.cue_vectors, actor)
                & (vectors.space == text_space()),
            )
        )
    ).one()
    f = t.frame_batches.c
    count, first, last, indexed_clips = (
        await db.execute(
            select(
                func.coalesce(func.sum(func.jsonb_array_length(f.times_ms)), 0),
                func.min(f.times_ms[0].as_integer()),
                func.max(f.times_ms[-1].as_integer()),
                clip_count(actor, revision),
            ).where(
                within(t.frame_batches, actor), f.revision_id == revision, f.space == image_space()
            )
        )
    ).one()
    auto = await db.scalar(
        select(t.streams.c.id)
        .where(
            within(t.streams, actor),
            t.streams.c.revision_id == revision,
            automatic_speech(t.streams.c.codec),
        )
        .limit(1)
    )
    return {
        "cue_count": total,
        "embedded_cues": saved,
        "frame_count": count,
        "clip_count": indexed_clips,
        "first_frame_ms": first,
        "last_frame_ms": last,
        "automatic": auto is not None,
    }
