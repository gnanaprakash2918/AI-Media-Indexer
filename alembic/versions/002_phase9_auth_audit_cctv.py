"""phase9_auth_audit_cctv

Revision ID: 002_phase9_auth_audit_cctv
Revises: 001_unified_timeline
Create Date: 2026-11-30 12:55:00.000000
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "002_phase9_auth_audit_cctv"
down_revision: str | Sequence[str] | None = "001_unified_timeline"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "videos",
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "videos",
        sa.Column("camera_id", sa.String(length=128), nullable=True),
    )
    op.create_index(op.f("ix_videos_captured_at"), "videos", ["captured_at"], unique=False)
    op.create_index(op.f("ix_videos_camera_id"), "videos", ["camera_id"], unique=False)

    op.create_table(
        "tenant_api_keys",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("library_id", sa.UUID(), nullable=False),
        sa.Column("key_prefix", sa.String(length=24), nullable=False),
        sa.Column("key_hash", sa.String(length=128), nullable=False),
        sa.Column("subject", sa.String(length=255), nullable=False),
        sa.Column("scopes", postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["library_id"], ["libraries.id"], name=op.f("fk_tenant_api_keys_library_id_libraries"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tenant_api_keys")),
        sa.UniqueConstraint("key_hash", name=op.f("uq_tenant_api_keys_key_hash")),
    )
    op.create_index(op.f("ix_tenant_api_keys_key_prefix"), "tenant_api_keys", ["key_prefix"], unique=False)
    op.create_index(op.f("ix_tenant_api_keys_library_id"), "tenant_api_keys", ["library_id"], unique=False)

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("library_id", sa.UUID(), nullable=True),
        sa.Column("actor_id", sa.String(length=255), nullable=False),
        sa.Column("action", sa.String(length=128), nullable=False),
        sa.Column("resource_type", sa.String(length=64), nullable=False),
        sa.Column("resource_id", sa.String(length=128), nullable=True),
        sa.Column("query_text", sa.Text(), nullable=True),
        sa.Column("client_ip", sa.String(length=64), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["library_id"], ["libraries.id"], name=op.f("fk_audit_logs_library_id_libraries"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_audit_logs")),
    )
    op.create_index(op.f("ix_audit_logs_action"), "audit_logs", ["action"], unique=False)
    op.create_index(op.f("ix_audit_logs_library_id"), "audit_logs", ["library_id"], unique=False)
    op.create_index("ix_audit_logs_library_created", "audit_logs", ["library_id", sa.text("created_at DESC")], unique=False)

    op.create_table(
        "cctv_rule_events",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("library_id", sa.UUID(), nullable=False),
        sa.Column("video_id", sa.UUID(), nullable=False),
        sa.Column("camera_id", sa.String(length=128), nullable=True),
        sa.Column("rule_type", sa.String(length=64), nullable=False),
        sa.Column("track_id", sa.String(length=128), nullable=True),
        sa.Column("severity", sa.String(length=32), server_default=sa.text("'info'"), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("span", postgresql.INT8RANGE(), nullable=False),
        sa.Column("bbox", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["library_id"], ["libraries.id"], name=op.f("fk_cctv_rule_events_library_id_libraries"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["video_id"], ["videos.id"], name=op.f("fk_cctv_rule_events_video_id_libraries"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_cctv_rule_events")),
    )
    op.create_index(op.f("ix_cctv_rule_events_camera_id"), "cctv_rule_events", ["camera_id"], unique=False)
    op.create_index(op.f("ix_cctv_rule_events_library_id"), "cctv_rule_events", ["library_id"], unique=False)
    op.create_index(op.f("ix_cctv_rule_events_occurred_at"), "cctv_rule_events", ["occurred_at"], unique=False)
    op.create_index(op.f("ix_cctv_rule_events_rule_type"), "cctv_rule_events", ["rule_type"], unique=False)
    op.create_index(op.f("ix_cctv_rule_events_video_id"), "cctv_rule_events", ["video_id"], unique=False)
    op.create_index("ix_cctv_rule_events_span_gist", "cctv_rule_events", ["span"], unique=False, postgresql_using="gist")


def downgrade() -> None:
    op.drop_index("ix_cctv_rule_events_span_gist", table_name="cctv_rule_events")
    op.drop_index(op.f("ix_cctv_rule_events_video_id"), table_name="cctv_rule_events")
    op.drop_index(op.f("ix_cctv_rule_events_rule_type"), table_name="cctv_rule_events")
    op.drop_index(op.f("ix_cctv_rule_events_occurred_at"), table_name="cctv_rule_events")
    op.drop_index(op.f("ix_cctv_rule_events_library_id"), table_name="cctv_rule_events")
    op.drop_index(op.f("ix_cctv_rule_events_camera_id"), table_name="cctv_rule_events")
    op.drop_table("cctv_rule_events")

    op.drop_index("ix_audit_logs_library_created", table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_library_id"), table_name="audit_logs")
    op.drop_index(op.f("ix_audit_logs_action"), table_name="audit_logs")
    op.drop_table("audit_logs")

    op.drop_index(op.f("ix_tenant_api_keys_library_id"), table_name="tenant_api_keys")
    op.drop_index(op.f("ix_tenant_api_keys_key_prefix"), table_name="tenant_api_keys")
    op.drop_table("tenant_api_keys")

    op.drop_index(op.f("ix_videos_camera_id"), table_name="videos")
    op.drop_index(op.f("ix_videos_captured_at"), table_name="videos")
    op.drop_column("videos", "camera_id")
    op.drop_column("videos", "captured_at")
