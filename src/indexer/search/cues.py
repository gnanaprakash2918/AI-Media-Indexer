"""Cue identities shared by transcript readers, editors and rebuilds."""

import unicodedata

from sqlalchemy import Text, case, func, literal_column, select
from sqlalchemy.dialects.postgresql import distinct_on

from indexer.db import tables as t
from indexer.db.scope import latest_revision, within
from indexer.search.parse import ADJACENT, FRAGMENT, SCATTERED, WHOLE

DASHES = "-‐‑–—"
SPACES = " " * len(DASHES)
SPLIT_DASHES = str.maketrans(DASHES, SPACES)


def term_match(excerpt, query):
    """Return the SQL predicate and a stable ordinal grade for unquoted terms."""
    # Compare the same current text on both paths. Never alter the cited excerpt.
    config = literal_column("'simple'", type_=Text())
    # UTF-8 ASCII rows are already normalized. Avoid the Unicode conversion
    # for every occurrence of a common query in a long transcript.
    normalized = case(
        (func.octet_length(excerpt) == func.length(excerpt), excerpt),
        else_=func.normalize(excerpt, literal_column("NFKC")),
    )
    text = func.lower(normalized)
    words = unicodedata.normalize("NFKC", query).lower()
    substring = text.contains(words, autoescape=True)
    # The full-text parser drops these symbols. A mention of C is not C++.
    if any(c in words for c in "+#%@") or not any(c.isalnum() for c in words):
        return substring, case((text == words, WHOLE), else_=ADJACENT)
    document = func.to_tsvector(config, text)
    all_terms = document.bool_op("@@")(func.plainto_tsquery(config, words))
    # PostgreSQL indexes a hyphenated word and its components at consecutive
    # positions. For proximity only, avoid inserting the compound between them.
    phrase = func.to_tsvector(config, func.translate(text, DASHES, SPACES)).bool_op("@@")(
        func.phraseto_tsquery(config, words.translate(SPLIT_DASHES))
    )
    # Preserve substring recall, including text without whitespace boundaries.
    # Scores order whole cues, adjacent terms, scattered terms and fragments.
    bounded = func.strpos(func.concat(" ", text, " "), f" {words} ") > 0
    grade = case(
        (text == words, WHOLE),
        (bounded, ADJACENT),
        (phrase, ADJACENT),
        (all_terms, SCATTERED),
        else_=FRAGMENT,
    )
    return substring | all_terms, grade


def active_ids(actor, revision):
    o, pub, lib = t.observations.c, t.publications.c, t.libraries.c
    # The revision is constant for this read. Check once in the same statement
    # instead of joining the revision history once per observation.
    current = (
        select(t.revisions.c.id)
        .where(t.revisions.c.id == revision, latest_revision(actor))
        .exists()
    )
    generation = (
        select(lib.active_generation_id)
        .where(lib.id == actor["library_id"], lib.tenant_id == actor["tenant_id"])
        .scalar_subquery()
    )
    return (
        select(o.id)
        .join(t.publications, pub.partition_id == o.partition_id)
        .where(
            within(t.observations, actor),
            within(t.publications, actor),
            current,
            pub.generation_id == generation,
            o.revision_id == revision,
            o.channel == "subtitle",
        )
    )


def active_edit(actor, revision):
    c = t.corrections.c
    return (
        select(c.id)
        .where(within(t.corrections, actor), c.target_ref.in_(active_ids(actor, revision)))
        .limit(1)
    )


def latest_edits(user):
    """One scoped edit per target for bulk scans of the published transcript."""
    c = t.corrections.c
    return (
        select(c.target_ref, c.patch["text"].astext.label("text"), c.new_revision)
        .where(within(t.corrections, user))
        .ext(distinct_on(c.target_ref))
        .order_by(c.target_ref, c.new_revision.desc())
        .subquery("latest_edits")
    )


def projected_text():
    c, o = t.corrections.c, t.observations.c
    latest = (
        select(c.patch["text"].astext)
        .where(c.target_ref == o.id, c.library_id == o.library_id, c.tenant_id == o.tenant_id)
        .order_by(c.new_revision.desc())
        .limit(1)
        .correlate(t.observations)
    )
    return func.coalesce(latest.scalar_subquery(), o.text)


def projected_revision():
    c, o = t.corrections.c, t.observations.c
    return func.coalesce(
        select(func.max(c.new_revision))
        .where(c.target_ref == o.id, c.library_id == o.library_id, c.tenant_id == o.tenant_id)
        .correlate(t.observations)
        .scalar_subquery(),
        0,
    )


async def subtitle_rows(db, actor, generation, revisions):
    """Stream the current text of published cues for a page of approved revisions."""
    o, pub = t.observations.c, t.publications.c
    # Most cues have no edits. The uncorrelated membership test can be hashed
    # once per page. Fetch the latest text only for targets that have edits.
    edited = select(t.corrections.c.target_ref).where(within(t.corrections, actor))
    text = case((o.id.in_(edited), projected_text()), else_=o.text)
    statement = (
        select(o.revision_id, o.start_ms, o.end_ms, text.label("text"))
        .join(t.publications, pub.partition_id == o.partition_id)
        .where(
            within(t.observations, actor),
            within(t.publications, actor),
            pub.generation_id == generation,
            o.revision_id.in_(revisions),
            o.channel == "subtitle",
            o.end_ms > 0,
        )
        .order_by(o.revision_id, o.start_ms, o.id)
        .execution_options(yield_per=512)
    )
    async with db.stream(statement) as stream:
        async for batch in stream.partitions(512):
            for row in batch:
                yield row
