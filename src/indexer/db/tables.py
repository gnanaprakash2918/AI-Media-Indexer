"""Ordered additive schema groups. Freeze each group once released."""

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    LargeBinary,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()
groups: dict[int, list[Table]] = {}


def col(name, kind=Text, default=None, nullable=False):
    return Column(name, kind, nullable=nullable, server_default=default)


def uid():
    return Column("id", Uuid, primary_key=True, server_default=func.gen_random_uuid())


def moment(name):
    return col(name, DateTime(timezone=True), func.now())


def table(group, name, *args):
    result = Table(name, metadata, *args)
    groups.setdefault(group, []).append(result)
    return result


def scoped(group, name, *args):
    return table(
        group,
        name,
        uid(),
        col("tenant_id", Uuid),
        col("library_id", Uuid),
        moment("created_at"),
        ForeignKeyConstraint(["tenant_id", "library_id"], ["libraries.tenant_id", "libraries.id"]),
        UniqueConstraint("tenant_id", "library_id", "id"),
        *args,
    )


def ref(field, parent):
    return ForeignKeyConstraint(
        ["tenant_id", "library_id", field],
        [parent + ".tenant_id", parent + ".library_id", parent + ".id"],
    )


def unique(*keys):
    return UniqueConstraint("tenant_id", "library_id", *keys)


def optional(field, kind=Text):
    return col(field, kind, nullable=True)


def counter(name):
    return col(name, BigInteger, "0")


tenants = table(1, "tenants", uid())
libraries = table(
    1,
    "libraries",
    uid(),
    Column("tenant_id", Uuid, ForeignKey("tenants.id"), nullable=False),
    col("title"),
    counter("epoch"),
    optional("active_generation_id", Uuid),
    UniqueConstraint("tenant_id", "id"),
)
principals = table(1, "principals", uid(), col("subject_ref"), UniqueConstraint("subject_ref"))
sessions = table(
    1,
    "sessions",
    uid(),
    Column("principal_id", Uuid, ForeignKey("principals.id"), nullable=False),
    col("csrf"),
    col("expires_at", DateTime(timezone=True)),
)
memberships = scoped(
    1,
    "memberships",
    Column("principal_id", Uuid, ForeignKey("principals.id"), nullable=False),
    col("role"),
    col("state"),
    unique("principal_id"),
)
sources = scoped(1, "sources", col("title"), col("kind"), col("state"), counter("review_version"))
revisions = scoped(
    1,
    "revisions",
    col("video_id", Uuid),
    ref("video_id", "sources"),
    col("version", BigInteger),
    col("object_ref"),
    col("object_version"),
    col("size", BigInteger),
    col("content_digest"),
    optional("duration_ms", BigInteger),
    unique("video_id", "version"),
    CheckConstraint("size>0 and version>0"),
)
generations = scoped(
    1,
    "generations",
    optional("parent_id", Uuid),
    ref("parent_id", "generations"),
    col("state"),
    col("model_set"),
    counter("snapshot_seq"),
)
participants = scoped(1, "participants", col("private_ref"), unique("private_ref"))
bindings = scoped(
    1,
    "owner_bindings",
    Column("principal_id", Uuid, ForeignKey("principals.id"), nullable=False),
    col("participant_id", Uuid),
    ref("participant_id", "participants"),
    moment("verified_at"),
    col("expires_at", DateTime(timezone=True)),
    col("state"),
)
grants = scoped(
    1,
    "grants",
    col("participant_id", Uuid),
    ref("participant_id", "participants"),
    col("purpose"),
    col("subject_scope"),
    moment("valid_from"),
    col("valid_to", DateTime(timezone=True)),
    col("state"),
    col("review_ref"),
)
reviews = scoped(
    1,
    "review_ranges",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("start_ms", BigInteger),
    col("end_ms", BigInteger),
    CheckConstraint("start_ms>=0 and start_ms<end_ms"),
    col("modality"),
    optional("participant_id", Uuid),
    ref("participant_id", "participants"),
    col("decision"),
    col("reviewer", Uuid),
    col("purpose"),
    counter("epoch"),
    Index("review_time", "tenant_id", "library_id", "revision_id", "start_ms"),
)
denials = scoped(
    1,
    "denials",
    col("opaque_subject_ref"),
    counter("epoch"),
    moment("effective_at"),
    col("purpose"),
    unique("epoch"),
)
dependencies = scoped(
    1,
    "dependencies",
    col("input_kind"),
    col("input_id", Uuid),
    col("output_kind"),
    col("output_id", Uuid),
    col("purpose"),
    Index("dependencies_in", "library_id", "input_id"),
    Index("dependencies_out", "library_id", "output_id"),
)

jobs = scoped(
    2,
    "jobs",
    col("work_key"),
    col("stage"),
    optional("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("input_version"),
    col("state"),
    counter("priority"),
    moment("ready_at"),
    counter("token"),
    optional("owner"),
    optional("expiry", DateTime(timezone=True)),
    counter("epoch"),
    counter("revision"),
    optional("error_code"),
    unique("work_key"),
    Index("ready_jobs", "priority", "ready_at", postgresql_where=text("state='ready'")),
    Index("expired_jobs", "expiry", postgresql_where=text("expiry is not null")),
)
parents = scoped(
    2,
    "job_parents",
    col("job_id", Uuid),
    ref("job_id", "jobs"),
    col("parent_id", Uuid),
    ref("parent_id", "jobs"),
    unique("job_id", "parent_id"),
)
attempts = scoped(
    2,
    "attempts",
    col("job_id", Uuid),
    ref("job_id", "jobs"),
    counter("token"),
    moment("started_at"),
    col("outcome"),
    optional("error_code"),
    unique("job_id", "token"),
)
receipts = scoped(
    2,
    "receipts",
    col("work_key"),
    counter("batch_no"),
    counter("cursor"),
    col("output_digest"),
    counter("row_count"),
    unique("work_key", "batch_no"),
)
artifacts = scoped(
    2,
    "artifacts",
    col("attempt_id", Uuid),
    ref("attempt_id", "attempts"),
    col("object_ref"),
    col("version"),
    col("kind"),
    counter("size"),
    col("state"),
    optional("expires_at", DateTime(timezone=True)),
)
outbox = scoped(
    2,
    "outbox",
    col("seq", BigInteger),
    col("topic"),
    col("payload", JSONB),
    optional("sent_at", DateTime(timezone=True)),
    unique("seq"),
    # Migration 021 owns this index, including fresh installs through 002.
    Index(
        "outbox_resource_seq",
        "tenant_id",
        "library_id",
        text("(payload ->> 'resource')"),
        "seq",
    ).ddl_if(callable_=lambda *args, **kwargs: False),
)
invalidations = scoped(2, "invalidations", counter("epoch"), col("resource_ref", Uuid))

uploads = scoped(
    3,
    "uploads",
    col("principal_id", Uuid),
    col("name_display"),
    col("size", BigInteger),
    col("part_size", BigInteger),
    col("kind"),
    col("language"),
    col("state"),
    optional("expected_digest"),
    optional("binding", Uuid),
    ref("binding", "uploads"),
    optional("object_ref"),
    optional("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("expires_at", DateTime(timezone=True)),
)
parts = scoped(
    3,
    "parts",
    col("upload_id", Uuid),
    ref("upload_id", "uploads"),
    counter("ordinal"),
    counter("size"),
    col("digest"),
    col("object_ref"),
    col("version"),
    unique("upload_id", "ordinal"),
)
streams = scoped(
    3,
    "streams",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    counter("ordinal"),
    col("kind"),
    col("codec"),
    col("tb_num", BigInteger),
    col("tb_den", BigInteger),
    counter("origin_pts"),
    optional("language"),
    counter("rotation"),
    optional("layout"),
    col("details", JSONB),
    unique("revision_id", "ordinal"),
    CheckConstraint("tb_num>0 and tb_den>0"),
)
maps = scoped(
    3,
    "clock_maps",
    col("stream_id", Uuid),
    ref("stream_id", "streams"),
    col("continuity_id"),
    counter("src_start"),
    counter("src_end"),
    counter("elapsed_anchor"),
    counter("output_start"),
    counter("output_end"),
    counter("slope_num"),
    counter("slope_den"),
    CheckConstraint("slope_num>0 and slope_den>0"),
)
renditions = scoped(
    3,
    "renditions",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("object_ref"),
    col("version"),
    col("size", BigInteger),
    col("mime"),
    unique("revision_id"),
)


def span():
    return [
        col("start_ms", BigInteger),
        col("end_ms", BigInteger),
        col("continuity_id"),
        col("start_pts", BigInteger),
        col("end_pts", BigInteger),
        CheckConstraint("start_ms<end_ms and start_pts<end_pts"),
    ]


def evidence(group, name, *args):
    return scoped(group, name, col("revision_id", Uuid), ref("revision_id", "revisions"), *args)


segments = evidence(
    4, "segments", *span(), col("level"), col("segmentation_version"), optional("parent_id", Uuid)
)
partitions = evidence(
    4,
    "partitions",
    *span(),
    col("channel"),
    col("digest"),
    col("clock_ref", Uuid),
    ref("clock_ref", "streams"),
)
observations = evidence(
    4,
    "observations",
    *span(),
    col("partition_id", Uuid),
    ref("partition_id", "partitions"),
    col("stream_id", Uuid),
    ref("stream_id", "streams"),
    col("channel"),
    col("text"),
    col("language"),
    col("uncertainty", JSONB),
    col("provider_key"),
    col("provenance"),
    Index("observation_time", "library_id", "revision_id", "start_ms", "id"),
    # Migration 004 creates both expressions explicitly after table.create().
    # Describe them for schema comparison without emitting duplicate DDL.
    Index(
        "observation_terms",
        text("to_tsvector('simple'::regconfig, text)"),
        postgresql_using="gin",
    ).ddl_if(callable_=lambda *args, **kwargs: False),
    Index(
        "observation_range",
        text("int8range(start_ms, end_ms, '[)'::text)"),
        postgresql_using="gist",
    ).ddl_if(callable_=lambda *args, **kwargs: False),
)
links = scoped(
    4,
    "segment_observations",
    col("segment_id", Uuid),
    ref("segment_id", "segments"),
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    unique("segment_id", "observation_id"),
)
coverage = evidence(
    4,
    "coverage",
    *span(),
    col("channel"),
    col("predicate_class"),
    col("state"),
    col("method"),
    optional("reason"),
)
publications = scoped(
    4,
    "publications",
    col("generation_id", Uuid),
    ref("generation_id", "generations"),
    col("partition_id", Uuid),
    ref("partition_id", "partitions"),
    col("checks", JSONB),
    moment("published_at"),
    unique("generation_id", "partition_id"),
)

cores = scoped(
    5,
    "cores",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("stream_id", Uuid),
    ref("stream_id", "streams"),
    col("ordinal", BigInteger),
    col("start_pts", BigInteger),
    col("end_pts", BigInteger),
    col("read_start", BigInteger),
    col("read_end", BigInteger),
    col("cursor", BigInteger),
    unique("stream_id", "ordinal"),
)
anchors = scoped(
    5,
    "anchors",
    col("stream_id", Uuid),
    ref("stream_id", "streams"),
    col("continuity_id"),
    col("pts", BigInteger),
    col("byte_offset", BigInteger),
    unique("stream_id", "continuity_id", "pts"),
)
sample_requests = scoped(
    6,
    "sample_requests",
    col("core_id", Uuid),
    ref("core_id", "cores"),
    col("target_pts", BigInteger),
    optional("actual_pts", BigInteger),
    col("reason"),
    col("state"),
)
features = scoped(
    6,
    "features",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("blob_ref"),
    col("format"),
    col("shape", JSONB),
)
utterances = scoped(
    7,
    "utterances",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("language"),
    col("language_score", Float),
    CheckConstraint("language_score between 0 and 1"),
    col("alternatives", JSONB),
)
word_blocks = scoped(
    7,
    "word_blocks",
    col("utterance_id", Uuid),
    ref("utterance_id", "utterances"),
    col("first_ordinal", BigInteger),
    col("count", BigInteger),
    col("clock_ref", Uuid),
    ref("clock_ref", "streams"),
    col("packed_words", JSONB),
)
translations = scoped(
    7,
    "translations",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("language"),
    col("text"),
    col("alignment_ref"),
    col("model_key"),
)
postings = scoped(
    8,
    "postings",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("analyzer"),
    col("original_offsets", JSONB),
    col("terms", JSONB),
)
vectors = scoped(
    8,
    "vectors",
    col("space"),
    col("point_id", Uuid),
    col("input_key"),
    col("vector_version"),
    unique("space", "point_id"),
)
occurrences = scoped(
    8,
    "occurrences",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("vector_id", Uuid),
    ref("vector_id", "vectors"),
    col("ordinal", BigInteger),
    unique("observation_id", "vector_id", "ordinal"),
)
projections = scoped(
    8,
    "projections",
    col("partition_id", Uuid),
    ref("partition_id", "partitions"),
    col("space"),
    col("expected", BigInteger),
    col("acknowledged", BigInteger),
    col("digest"),
)

tracks = scoped(
    9,
    "tracks",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("kind"),
    col("session_id", Uuid),
    col("birth_key"),
    col("label"),
    col("state"),
    unique("session_id", "birth_key"),
)
fragments = scoped(
    9,
    "fragments",
    col("track_id", Uuid),
    ref("track_id", "tracks"),
    *span(),
    col("confidence", Float),
    CheckConstraint("confidence between 0 and 1"),
    col("method"),
)
turns = scoped(
    9,
    "turns",
    col("fragment_id", Uuid),
    ref("fragment_id", "fragments"),
    optional("overlap_group", Uuid),
    col("language"),
)
corrections = scoped(
    9,
    "corrections",
    col("target_ref", Uuid),
    col("expected_revision", BigInteger),
    col("new_revision", BigInteger),
    col("action"),
    col("patch", JSONB),
    col("actor", Uuid),
    col("reason_code"),
    optional("supersedes", Uuid),
    ref("supersedes", "corrections"),
    col("idempotency_key"),
    unique("actor", "idempotency_key"),
    unique("target_ref", "new_revision"),
)
word_links = scoped(
    9,
    "word_links",
    col("turn_id", Uuid),
    ref("turn_id", "turns"),
    col("word_block_id", Uuid),
    ref("word_block_id", "word_blocks"),
    col("word_index", BigInteger),
    col("score", Float),
    CheckConstraint("score between 0 and 1"),
)
detections = scoped(
    10,
    "detections",
    col("fragment_id", Uuid),
    ref("fragment_id", "fragments"),
    col("pts", BigInteger),
    col("box", JSONB),
    col("class"),
    col("score", Float),
    CheckConstraint("score between 0 and 1"),
    col("status"),
)
associations = scoped(
    10,
    "associations",
    col("left_id", Uuid),
    ref("left_id", "tracks"),
    col("right_id", Uuid),
    ref("right_id", "tracks"),
    col("kind"),
    col("score", Float),
    CheckConstraint("score between 0 and 1"),
    col("evidence_id", Uuid),
    ref("evidence_id", "observations"),
)
tracker_snapshots = scoped(
    10,
    "tracker_snapshots",
    col("core_id", Uuid),
    ref("core_id", "cores"),
    col("sequence", BigInteger),
    col("birth_counter", BigInteger),
    col("state_ref"),
    unique("core_id", "sequence"),
)
mask_prompts = scoped(
    11,
    "mask_prompts",
    col("track_id", Uuid),
    ref("track_id", "tracks"),
    col("anchor_pts", BigInteger),
    col("points", JSONB),
    col("box", JSONB),
    col("revision", BigInteger),
)
mask_chunks = scoped(
    11,
    "mask_chunks",
    col("prompt_id", Uuid),
    ref("prompt_id", "mask_prompts"),
    *span(),
    col("codec"),
    col("object_ref"),
    col("complete", Boolean),
)
mask_reviews = scoped(
    11,
    "mask_reviews",
    col("chunk_id", Uuid),
    ref("chunk_id", "mask_chunks"),
    col("state"),
    col("reviewer", Uuid),
)
av_decisions = scoped(
    12,
    "av_decisions",
    col("turn_id", Uuid),
    ref("turn_id", "turns"),
    optional("face_track_id", Uuid),
    ref("face_track_id", "tracks"),
    *span(),
    col("verdict"),
    col("confidence", Float),
    CheckConstraint("confidence between 0 and 1"),
    col("margin", Float),
    CheckConstraint("margin between 0 and 1"),
    col("sync_ms", BigInteger),
    col("coverage", Float),
    CheckConstraint("coverage between 0 and 1"),
    col("evidence_ids", JSONB),
    col("calibration"),
)
entities = scoped(
    13,
    "entities",
    col("kind"),
    col("display"),
    col("state"),
    optional("participant_id", Uuid),
    ref("participant_id", "participants"),
)
mentions = scoped(
    13,
    "mentions",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("cp_start", BigInteger),
    col("cp_end", BigInteger),
    col("raw"),
    col("kind"),
    col("language"),
    col("score", Float),
    CheckConstraint("score between 0 and 1"),
)
aliases = scoped(
    13,
    "aliases",
    col("entity_id", Uuid),
    ref("entity_id", "entities"),
    col("surface"),
    col("normalized"),
    col("language"),
    col("review_id", Uuid),
)
nodes = scoped(13, "nodes", col("kind"), col("source_key", Uuid))
edges = scoped(
    13,
    "edges",
    col("from_node", Uuid),
    ref("from_node", "nodes"),
    col("predicate"),
    col("to_node", Uuid),
    ref("to_node", "nodes"),
    col("state"),
    col("score", Float),
    CheckConstraint("score between 0 and 1"),
    optional("reviewer", Uuid),
    col("revision", BigInteger),
    unique("from_node", "predicate", "to_node", "revision"),
)
edge_evidence = scoped(
    13,
    "edge_evidence",
    col("edge_id", Uuid),
    ref("edge_id", "edges"),
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    optional("review_ref", Uuid),
)
query_runs = scoped(
    14,
    "query_runs",
    col("principal_id", Uuid),
    col("snapshot", Uuid),
    ref("snapshot", "generations"),
    col("plan_ref"),
    col("mode"),
    col("state"),
    col("expires_at", DateTime(timezone=True)),
)
scan_pages = scoped(
    14,
    "scan_pages",
    col("run_id", Uuid),
    ref("run_id", "query_runs"),
    col("partition_id", Uuid),
    ref("partition_id", "partitions"),
    col("cursor"),
    col("counters", JSONB),
    col("heap_ref"),
)
saved_queries = scoped(
    14, "saved_queries", col("principal_id", Uuid), col("encrypted_definition_ref")
)
live_sessions = scoped(
    15,
    "live_sessions",
    col("source_id", Uuid),
    ref("source_id", "sources"),
    col("continuity_id"),
    col("next_sequence", BigInteger),
    col("watermark", BigInteger),
)
live_fragments = scoped(
    15,
    "live_fragments",
    col("session_id", Uuid),
    ref("session_id", "live_sessions"),
    col("sequence", BigInteger),
    *span(),
    col("object_ref"),
    optional("sealed_revision_id", Uuid),
    ref("sealed_revision_id", "revisions"),
    col("clock_map_id", Uuid),
    ref("clock_map_id", "clock_maps"),
    col("state"),
    unique("session_id", "sequence"),
)
live_offsets = scoped(
    15,
    "live_offsets",
    col("session_id", Uuid),
    ref("session_id", "live_sessions"),
    col("channel"),
    col("watermark", BigInteger),
    col("cursor"),
    unique("session_id", "channel"),
)

rebuilds = scoped(
    16,
    "rebuilds",
    col("correction_id", Uuid),
    ref("correction_id", "corrections"),
    col("prior_partition_id", Uuid),
    ref("prior_partition_id", "partitions"),
    optional("next_partition_id", Uuid),
    ref("next_partition_id", "partitions"),
    col("status"),
)
exports = scoped(
    17,
    "exports",
    col("principal_id", Uuid),
    col("purpose"),
    col("manifest_ref"),
    col("epoch", BigInteger),
    col("expires_at", DateTime(timezone=True)),
    col("state"),
)
audit = scoped(
    17,
    "audit",
    col("actor_ref"),
    col("action"),
    col("resource_ref"),
    col("outcome"),
    col("time", DateTime(timezone=True)),
)
purge_tasks = scoped(
    17,
    "purge_tasks",
    col("denial_id", Uuid),
    ref("denial_id", "denials"),
    col("sink"),
    col("cursor"),
    col("status"),
    optional("last_attempt", DateTime(timezone=True)),
    unique("denial_id", "sink"),
)
purge_receipts = scoped(
    17,
    "purge_receipts",
    col("task_id", Uuid),
    ref("task_id", "purge_tasks"),
    col("confirmed_count", BigInteger),
    col("completed_at", DateTime(timezone=True)),
    unique("task_id"),
)

frame_batches = scoped(
    18,
    "frame_batches",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("space"),
    col("ordinal", BigInteger),
    col("times_ms", JSONB),
    col("embeddings", LargeBinary),
    unique("revision_id", "space", "ordinal"),
    CheckConstraint(
        "jsonb_array_length(times_ms) between 1 and 16 and octet_length(embeddings)=jsonb_array_length(times_ms)*3072"
    ),
)

cue_vectors = scoped(
    19,
    "cue_vectors",
    col("observation_id", Uuid),
    ref("observation_id", "observations"),
    col("space"),
    col("version", BigInteger),
    col("embedding", LargeBinary),
    unique("observation_id", "space"),
    CheckConstraint("octet_length(embedding)=4096"),
)

# Independent of upload/attempt lifetimes so a deleted parent cannot lose its cleanup.
disposals = scoped(
    20,
    "object_disposals",
    col("backend"),
    col("object_keys", JSONB),
    optional("attempt_id", Uuid),
    Index("disposal_queue", "backend", "created_at"),
)
approvals = scoped(
    20,
    "upload_approvals",
    col("revision_id", Uuid),
    ref("revision_id", "revisions"),
    col("principal_id", Uuid),
    col("epoch", BigInteger),
    col("key_digest"),
    col("body_digest"),
    col("result", JSONB),
    unique("revision_id", "principal_id", "key_digest"),
)


disposal_retries = table(
    22,
    "disposal_retries",
    Column(
        "task_id", Uuid, ForeignKey("object_disposals.id", ondelete="CASCADE"), primary_key=True
    ),
    counter("failures"),
    col("retry_at", DateTime(timezone=True)),
)
