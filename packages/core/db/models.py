from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    asc,
    desc,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import INT8RANGE, JSONB, TSVECTOR, UUID, Range
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

POSTGRES_NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

_EMPTY_DICT = text("'{}'::jsonb")
_EMPTY_LIST = text("'[]'::jsonb")
_EMPTY_STR = text("''")
_FALSE = text("false")


class Base(AsyncAttrs, DeclarativeBase):
    """Async-capable SQLAlchemy 2.0 declarative base for Postgres models."""

    metadata = MetaData(naming_convention=POSTGRES_NAMING_CONVENTION)


def ms_range(start_ms: int, end_ms: int) -> Range[int]:
    """Build a half-open integer-millisecond Postgres INT8RANGE [start_ms, end_ms)."""
    if start_ms < 0 or end_ms < start_ms:
        raise ValueError(f"Invalid millisecond range [{start_ms}, {end_ms})")
    return Range(start_ms, end_ms, bounds="[)")


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )


def _fk(target: str, *, ondelete: str = "CASCADE", index: bool = True) -> Mapped[uuid.UUID]:
    return mapped_column(
        UUID(as_uuid=True),
        ForeignKey(target, ondelete=ondelete),
        nullable=False,
        index=index,
    )


def _opt_fk(
    target: str, *, ondelete: str = "SET NULL", index: bool = True
) -> Mapped[uuid.UUID | None]:
    return mapped_column(
        UUID(as_uuid=True),
        ForeignKey(target, ondelete=ondelete),
        nullable=True,
        index=index,
    )


def _created_at_col() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


def _updated_at_col() -> Mapped[datetime]:
    return mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


def _metadata_col() -> Mapped[dict[str, Any]]:
    return mapped_column(
        "metadata", JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )


def _gist_span_index(table_name: str, column_name: str = "span") -> Index:
    return Index(f"ix_{table_name}_{column_name}_gist", column_name, postgresql_using="gist")


def _trgm_gin_index(table_name: str, column_name: str) -> Index:
    return Index(
        f"ix_{table_name}_{column_name}_trgm",
        column_name,
        postgresql_using="gin",
        postgresql_ops={column_name: "gin_trgm_ops"},
    )


class Library(Base):
    """Multi-tenant media library with locked embedding manifest and privacy flags."""

    __tablename__ = "libraries"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    model_manifest: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )
    face_id_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=_FALSE
    )
    created_at: Mapped[datetime] = _created_at_col()
    updated_at: Mapped[datetime] = _updated_at_col()

    videos: Mapped[list[Video]] = relationship(
        back_populates="library", cascade="all, delete-orphan"
    )
    canonical_entities: Mapped[list[CanonicalEntity]] = relationship(
        back_populates="library", cascade="all, delete-orphan"
    )
    model_runs: Mapped[list[ModelRun]] = relationship(
        back_populates="library", cascade="all, delete-orphan"
    )
    feedback_items: Mapped[list[Feedback]] = relationship(
        back_populates="library", cascade="all, delete-orphan"
    )
    eval_queries: Mapped[list[EvalQuery]] = relationship(
        back_populates="library", cascade="all, delete-orphan"
    )


class Video(Base):
    """Indexed media asset belonging to a library."""

    __tablename__ = "videos"
    __table_args__ = (
        UniqueConstraint("library_id", "content_hash", name="uq_videos_library_content_hash"),
        CheckConstraint("duration_ms >= 0", name="duration_nonneg"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID] = _fk("libraries.id")
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    duration_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    proxy_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    wav_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    sprites_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    modality_flags: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )
    captured_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    global_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default=text("'pending'")
    )
    created_at: Mapped[datetime] = _created_at_col()
    updated_at: Mapped[datetime] = _updated_at_col()

    library: Mapped[Library] = relationship(back_populates="videos")
    chunks: Mapped[list[ChunkState]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    shots: Mapped[list[Shot]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    events: Mapped[list[Event]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    scenes: Mapped[list[Scene]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    chapters: Mapped[list[Chapter]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )


class ChunkState(Base):
    """Per-video, per-chunk, per-stage worker queue state and retry tracking."""

    __tablename__ = "chunk_state"
    __table_args__ = (
        UniqueConstraint(
            "video_id", "chunk_idx", "stage", "stage_version",
            name="uq_chunk_state_video_chunk_stage_ver",
        ),
        Index(
            "ix_chunk_state_queue",
            "stage",
            "status",
            desc("priority"),
            asc("created_at"),
        ),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    chunk_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    end_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    stage_version: Mapped[str] = mapped_column(
        String(64), nullable=False, default="1", server_default=text("'1'")
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default=text("'pending'")
    )
    priority: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    retries: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    max_retries: Mapped[int] = mapped_column(
        Integer, nullable=False, default=3, server_default=text("3")
    )
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()
    updated_at: Mapped[datetime] = _updated_at_col()

    video: Mapped[Video] = relationship(back_populates="chunks")


class ModelRun(Base):
    """Audit log of model invocations, timings, parameters, and metrics."""

    __tablename__ = "model_runs"

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID | None] = _opt_fk("libraries.id", ondelete="CASCADE")
    video_id: Mapped[uuid.UUID | None] = _opt_fk("videos.id", ondelete="CASCADE")
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stage: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="success", server_default=text("'success'")
    )
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    params: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )
    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    library: Mapped[Library | None] = relationship(back_populates="model_runs")


class Feedback(Base):
    """User relevance and boundary feedback on search hits and events."""

    __tablename__ = "feedback"
    __table_args__ = (_gist_span_index("feedback"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID] = _fk("libraries.id")
    video_id: Mapped[uuid.UUID | None] = _opt_fk("videos.id", ondelete="CASCADE")
    event_id: Mapped[uuid.UUID | None] = _opt_fk("events.id")
    query_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    span: Mapped[Range[int] | None] = mapped_column(INT8RANGE, nullable=True)
    rating: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()

    library: Mapped[Library] = relationship(back_populates="feedback_items")


class EvalQuery(Base):
    """Gold evaluation queries with ground-truth millisecond spans."""

    __tablename__ = "eval_queries"
    __table_args__ = (_gist_span_index("eval_queries", "gt_span"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID | None] = _opt_fk("libraries.id", ondelete="CASCADE")
    video_id: Mapped[uuid.UUID | None] = _opt_fk("videos.id", ondelete="CASCADE")
    external_query_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    gt_span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    modalities: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=_EMPTY_LIST
    )
    domain: Mapped[str | None] = mapped_column(String(64), nullable=True)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    library: Mapped[Library | None] = relationship(back_populates="eval_queries")


class Chapter(Base):
    """Top-level chapter hierarchy segment within a video."""

    __tablename__ = "chapters"
    __table_args__ = (_gist_span_index("chapters"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    chapter_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default=_EMPTY_STR)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()

    video: Mapped[Video] = relationship(back_populates="chapters")
    scenes: Mapped[list[Scene]] = relationship(back_populates="chapter")


class Scene(Base):
    """HAVEN scene segment (S_tilde) grouping coherent events."""

    __tablename__ = "scenes"
    __table_args__ = (_gist_span_index("scenes"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    chapter_id: Mapped[uuid.UUID | None] = _opt_fk("chapters.id")
    scene_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default=_EMPTY_STR)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()

    video: Mapped[Video] = relationship(back_populates="scenes")
    chapter: Mapped[Chapter | None] = relationship(back_populates="scenes")
    events: Mapped[list[Event]] = relationship(back_populates="scene")


class CanonicalEntity(Base):
    """HAVEN canonical entity registry (E_g)."""

    __tablename__ = "canonical_entities"

    entity_id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID] = _fk("libraries.id")
    video_id: Mapped[uuid.UUID | None] = _opt_fk("videos.id", ondelete="CASCADE")
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(
        String(64), nullable=False, default="person", server_default=text("'person'")
    )
    aliases: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=_EMPTY_LIST
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default=_EMPTY_STR)
    speaker_cluster_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    face_cluster_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()
    updated_at: Mapped[datetime] = _updated_at_col()

    library: Mapped[Library] = relationship(back_populates="canonical_entities")
    event_captions: Mapped[list[EntityEventCaption]] = relationship(
        back_populates="entity", cascade="all, delete-orphan"
    )
    appearances: Mapped[list[Appearance]] = relationship(
        back_populates="entity", cascade="all, delete-orphan"
    )


class Shot(Base):
    """Detected camera shot boundary within a video."""

    __tablename__ = "shots"
    __table_args__ = (_gist_span_index("shots"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    shot_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    keyframe_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    transition_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    video: Mapped[Video] = relationship(back_populates="shots")
    events: Mapped[list[Event]] = relationship(back_populates="shot")


class Event(Base):
    """Core semantic event segment (caption, keyframes, idle flag, fused text)."""

    __tablename__ = "events"
    __table_args__ = (_gist_span_index("events"), _trgm_gin_index("events", "combined_text"))

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    shot_id: Mapped[uuid.UUID | None] = _opt_fk("shots.id")
    scene_id: Mapped[uuid.UUID | None] = _opt_fk("scenes.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    event_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_idle: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=_FALSE)
    keyframe_keys: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=_EMPTY_LIST
    )
    caption_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )
    combined_text: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=_EMPTY_STR
    )
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    video: Mapped[Video] = relationship(back_populates="events")
    shot: Mapped[Shot | None] = relationship(back_populates="events")
    scene: Mapped[Scene | None] = relationship(back_populates="events")
    entity_captions: Mapped[list[EntityEventCaption]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )
    outgoing_links: Mapped[list[EventLink]] = relationship(
        foreign_keys="EventLink.src_event_id",
        back_populates="src_event",
        cascade="all, delete-orphan",
    )
    incoming_links: Mapped[list[EventLink]] = relationship(
        foreign_keys="EventLink.dst_event_id",
        back_populates="dst_event",
        cascade="all, delete-orphan",
    )


class Voice(Base):
    """Speaker voice profile / cluster over an active span."""

    __tablename__ = "voices"
    __table_args__ = (_gist_span_index("voices"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    canonical_entity_id: Mapped[uuid.UUID | None] = _opt_fk("canonical_entities.entity_id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    speaker_cluster_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    display_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    sample_audio_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()


class TranscriptSegment(Base):
    """ASR transcript utterance segment."""

    __tablename__ = "transcript_segments"
    __table_args__ = (
        _gist_span_index("transcript_segments"),
        Index("ix_transcript_segments_text_tsv", "text_tsv", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    voice_id: Mapped[uuid.UUID | None] = _opt_fk("voices.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    segment_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    speaker_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    text_tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('simple', coalesce(text, ''))", persisted=True),
        nullable=False,
    )
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    words: Mapped[list[Word]] = relationship(
        back_populates="segment", cascade="all, delete-orphan"
    )


class Word(Base):
    """Word-level ASR alignment with Postgres FTS and trigram indexes."""

    __tablename__ = "words"
    __table_args__ = (
        _gist_span_index("words"),
        Index("ix_words_tsv", "tsv", postgresql_using="gin"),
        _trgm_gin_index("words", "text"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    segment_id: Mapped[uuid.UUID | None] = _opt_fk("transcript_segments.id", ondelete="CASCADE")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    word_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    speaker_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('simple', coalesce(text, ''))", persisted=True),
        nullable=False,
    )
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    segment: Mapped[TranscriptSegment | None] = relationship(back_populates="words")


class SpeakerTurn(Base):
    """Speaker diarization turn segment."""

    __tablename__ = "speaker_turns"
    __table_args__ = (_gist_span_index("speaker_turns"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    voice_id: Mapped[uuid.UUID | None] = _opt_fk("voices.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    speaker_cluster_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class OcrSpan(Base):
    """On-screen text span detected by OCR, indexed with pg_trgm and kind."""

    __tablename__ = "ocr_spans"
    __table_args__ = (
        _gist_span_index("ocr_spans"),
        _trgm_gin_index("ocr_spans", "text"),
        Index("ix_ocr_spans_video_kind", "video_id", "kind"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    kind: Mapped[str] = mapped_column(
        String(64), nullable=False, default="scene_text", server_default=text("'scene_text'")
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    bbox: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    keyframe_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class FaceTrack(Base):
    """Tracked face tubelet across frames."""

    __tablename__ = "face_tracks"
    __table_args__ = (_gist_span_index("face_tracks"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    canonical_entity_id: Mapped[uuid.UUID | None] = _opt_fk("canonical_entities.entity_id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    track_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    face_cluster_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    representative_box: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    trajectory: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=_EMPTY_LIST
    )
    thumbnail_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class ObjectTrack(Base):
    """Tracked object tubelet across frames."""

    __tablename__ = "object_tracks"
    __table_args__ = (_gist_span_index("object_tracks"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    canonical_entity_id: Mapped[uuid.UUID | None] = _opt_fk("canonical_entities.entity_id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    track_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    representative_box: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    trajectory: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=_EMPTY_LIST
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class AudioTag(Base):
    """Non-speech audio event tags (music, SFX, ambient sounds)."""

    __tablename__ = "audio_tags"
    __table_args__ = (_gist_span_index("audio_tags"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    label: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class EmotionSpan(Base):
    """Detected vocal or facial emotion spans."""

    __tablename__ = "emotion_spans"
    __table_args__ = (_gist_span_index("emotion_spans"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    emotion: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    modality: Mapped[str] = mapped_column(
        String(32), nullable=False, default="audio", server_default=text("'audio'")
    )
    scores: Mapped[dict[str, float]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_DICT
    )
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    speaker_cluster_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    chunk_idx: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class EntityEventCaption(Base):
    """HAVEN entity-grounded event caption (E_e)."""

    __tablename__ = "entity_event_captions"
    __table_args__ = (
        UniqueConstraint("entity_id", "event_id", name="uq_entity_event_captions_entity_event"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    entity_id: Mapped[uuid.UUID] = _fk("canonical_entities.entity_id")
    event_id: Mapped[uuid.UUID] = _fk("events.id")
    video_id: Mapped[uuid.UUID | None] = _opt_fk("videos.id", ondelete="CASCADE")
    focused_caption: Mapped[str] = mapped_column(Text, nullable=False)
    bbox: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    entity: Mapped[CanonicalEntity] = relationship(back_populates="event_captions")
    event: Mapped[Event] = relationship(back_populates="entity_captions")


class Appearance(Base):
    """Grounded timeline occurrence linking a canonical entity to tracks or events."""

    __tablename__ = "appearances"
    __table_args__ = (_gist_span_index("appearances"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    entity_id: Mapped[uuid.UUID] = _fk("canonical_entities.entity_id")
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    event_id: Mapped[uuid.UUID | None] = _opt_fk("events.id")
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    modality: Mapped[str] = mapped_column(
        String(32), nullable=False, default="vision", server_default=text("'vision'")
    )
    face_track_id: Mapped[uuid.UUID | None] = _opt_fk("face_tracks.id", index=False)
    object_track_id: Mapped[uuid.UUID | None] = _opt_fk("object_tracks.id", index=False)
    speaker_turn_id: Mapped[uuid.UUID | None] = _opt_fk("speaker_turns.id", index=False)
    bbox: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = _created_at_col()

    entity: Mapped[CanonicalEntity] = relationship(back_populates="appearances")


class EventLink(Base):
    """Directed semantic/temporal/causal link between two events."""

    __tablename__ = "links"
    __table_args__ = (
        UniqueConstraint("src_event_id", "dst_event_id", "link_type", name="uq_links_src_dst_type"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    video_id: Mapped[uuid.UUID | None] = _opt_fk("videos.id", ondelete="CASCADE")
    src_event_id: Mapped[uuid.UUID] = _fk("events.id")
    dst_event_id: Mapped[uuid.UUID] = _fk("events.id")
    link_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    evidence: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default=_EMPTY_STR)
    confidence: Mapped[float] = mapped_column(
        Float, nullable=False, default=1.0, server_default=text("1.0")
    )
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()

    src_event: Mapped[Event] = relationship(
        foreign_keys=[src_event_id], back_populates="outgoing_links"
    )
    dst_event: Mapped[Event] = relationship(
        foreign_keys=[dst_event_id], back_populates="incoming_links"
    )


class TenantApiKey(Base):
    """Library-scoped API key registry for multi-tenant authentication."""

    __tablename__ = "tenant_api_keys"

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID] = _fk("libraries.id")
    key_prefix: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    key_hash: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    scopes: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=_EMPTY_LIST
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = _created_at_col()


class AuditLog(Base):
    """Immutable tenant audit trail for face/person searches and sensitive operations."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_library_created", "library_id", desc("created_at")),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID | None] = _opt_fk("libraries.id", ondelete="CASCADE")
    actor_id: Mapped[str] = mapped_column(String(255), nullable=False)
    action: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    query_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    client_ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()


class CctvRuleEvent(Base):
    """Detected CCTV rule events (loitering, line crossing, plate hits) aligned to wall-clock."""

    __tablename__ = "cctv_rule_events"
    __table_args__ = (_gist_span_index("cctv_rule_events"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    library_id: Mapped[uuid.UUID] = _fk("libraries.id")
    video_id: Mapped[uuid.UUID] = _fk("videos.id")
    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    rule_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    track_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    severity: Mapped[str] = mapped_column(
        String(32), nullable=False, default="info", server_default=text("'info'")
    )
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    span: Mapped[Range[int]] = mapped_column(INT8RANGE, nullable=False)
    bbox: Mapped[dict[str, float] | None] = mapped_column(JSONB, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = _metadata_col()
    created_at: Mapped[datetime] = _created_at_col()


__all__ = [
    "POSTGRES_NAMING_CONVENTION",
    "Appearance",
    "AudioTag",
    "AuditLog",
    "Base",
    "CanonicalEntity",
    "CctvRuleEvent",
    "Chapter",
    "ChunkState",
    "EmotionSpan",
    "EntityEventCaption",
    "EvalQuery",
    "Event",
    "EventLink",
    "FaceTrack",
    "Feedback",
    "Library",
    "ModelRun",
    "ObjectTrack",
    "OcrSpan",
    "Scene",
    "Shot",
    "SpeakerTurn",
    "TenantApiKey",
    "TranscriptSegment",
    "Video",
    "Voice",
    "Word",
    "ms_range",
]
