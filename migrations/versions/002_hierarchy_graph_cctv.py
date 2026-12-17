"""Phase 4 hierarchy, social entity graph, and CCTV analytics tables.

Revision ID: 002_hierarchy_graph_cctv
Revises: 001_initial_schema
Create Date: 2026-12-17
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "002_hierarchy_graph_cctv"
down_revision = "001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "scenes",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("scene_index", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(512), nullable=False, server_default=""),
        sa.Column("summary", sa.Text(), nullable=False, server_default=""),
        sa.Column("start_ms", sa.BigInteger(), nullable=False),
        sa.Column("end_ms", sa.BigInteger(), nullable=False),
        sa.Column("entity_ids_json", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("manifest_hash", sa.String(64), nullable=True),
    )
    op.create_index("ix_scenes_video_span", "scenes", ["video_id", "start_ms", "end_ms"])

    op.create_table(
        "chapters",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chapter_index", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(512), nullable=False, server_default=""),
        sa.Column("summary", sa.Text(), nullable=False, server_default=""),
        sa.Column("start_ms", sa.BigInteger(), nullable=False),
        sa.Column("end_ms", sa.BigInteger(), nullable=False),
        sa.Column("manifest_hash", sa.String(64), nullable=True),
    )
    op.create_index("ix_chapters_video_span", "chapters", ["video_id", "start_ms", "end_ms"])

    op.create_table(
        "video_summaries",
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("global_summary", sa.Text(), nullable=False, server_default=""),
        sa.Column("themes_json", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("open_threads_json", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("manifest_hash", sa.String(64), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "event_links",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_event_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("events.id", ondelete="CASCADE"), nullable=False),
        sa.Column("target_event_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("events.id", ondelete="CASCADE"), nullable=False),
        sa.Column("link_type", sa.String(64), nullable=False, server_default="setup_payoff"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("evidence", sa.Text(), nullable=False, server_default=""),
    )
    op.create_index("ix_event_links_video_id", "event_links", ["video_id"])

    op.create_table(
        "appearances",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("entity_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("entities.id", ondelete="CASCADE"), nullable=False),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("start_ms", sa.BigInteger(), nullable=False),
        sa.Column("end_ms", sa.BigInteger(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False, server_default="track"),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
    )
    op.create_index("ix_appearances_entity_video", "appearances", ["entity_id", "video_id", "start_ms"])

    op.create_table(
        "entity_edges",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_entity_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("entities.id", ondelete="CASCADE"), nullable=False),
        sa.Column("target_entity_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("entities.id", ondelete="CASCADE"), nullable=False),
        sa.Column("co_occurrence_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("shared_duration_ms", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("relationship_hint", sa.String(128), nullable=False, server_default="co_appears"),
        sa.UniqueConstraint("video_id", "source_entity_id", "target_entity_id", name="uq_entity_edge"),
    )
    op.create_index("ix_entity_edges_video_id", "entity_edges", ["video_id"])

    op.create_table(
        "cctv_rule_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("video_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("camera_id", sa.String(128), nullable=False, server_default="cam_01"),
        sa.Column("rule_type", sa.String(64), nullable=False),
        sa.Column("track_id", sa.String(64), nullable=False),
        sa.Column("wall_clock_start", sa.DateTime(timezone=True), nullable=True),
        sa.Column("wall_clock_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("start_ms", sa.BigInteger(), nullable=False),
        sa.Column("end_ms", sa.BigInteger(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("metadata_json", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_cctv_video_time", "cctv_rule_events", ["video_id", "start_ms"])
    op.create_index("ix_cctv_rule_type", "cctv_rule_events", ["rule_type"])


def downgrade() -> None:
    for tbl in (
        "cctv_rule_events",
        "entity_edges",
        "appearances",
        "event_links",
        "video_summaries",
        "chapters",
        "scenes",
    ):
        op.drop_table(tbl)
