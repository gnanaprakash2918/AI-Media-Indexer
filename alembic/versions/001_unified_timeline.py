"""unified_timeline

Revision ID: 001_unified_timeline
Revises: 
Create Date: 2026-11-29 14:53:50.032790
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = '001_unified_timeline'
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.execute("CREATE EXTENSION IF NOT EXISTS btree_gist")
    op.create_table('libraries',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('name', sa.String(length=255), nullable=False),
    sa.Column('model_manifest', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('face_id_enabled', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_libraries')),
    sa.UniqueConstraint('name', name=op.f('uq_libraries_name'))
    )
    op.create_table('videos',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('library_id', sa.UUID(), nullable=False),
    sa.Column('title', sa.String(length=512), nullable=True),
    sa.Column('source_uri', sa.Text(), nullable=True),
    sa.Column('content_hash', sa.String(length=128), nullable=False),
    sa.Column('duration_ms', sa.BigInteger(), nullable=False),
    sa.Column('fps', sa.Float(), nullable=True),
    sa.Column('width', sa.Integer(), nullable=True),
    sa.Column('height', sa.Integer(), nullable=True),
    sa.Column('proxy_key', sa.Text(), nullable=True),
    sa.Column('wav_key', sa.Text(), nullable=True),
    sa.Column('sprites_key', sa.Text(), nullable=True),
    sa.Column('modality_flags', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('global_summary', sa.Text(), nullable=True),
    sa.Column('status', sa.String(length=32), server_default=sa.text("'pending'"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('duration_ms >= 0', name=op.f('ck_videos_duration_nonneg')),
    sa.ForeignKeyConstraint(['library_id'], ['libraries.id'], name=op.f('fk_videos_library_id_libraries'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_videos')),
    sa.UniqueConstraint('library_id', 'content_hash', name='uq_videos_library_content_hash')
    )
    op.create_index(op.f('ix_videos_content_hash'), 'videos', ['content_hash'], unique=False)
    op.create_index(op.f('ix_videos_library_id'), 'videos', ['library_id'], unique=False)
    op.create_table('audio_tags',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('label', sa.String(length=128), nullable=False),
    sa.Column('category', sa.String(length=64), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_audio_tags_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_audio_tags'))
    )
    op.create_index(op.f('ix_audio_tags_label'), 'audio_tags', ['label'], unique=False)
    op.create_index('ix_audio_tags_span_gist', 'audio_tags', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_audio_tags_video_id'), 'audio_tags', ['video_id'], unique=False)
    op.create_table('canonical_entities',
    sa.Column('entity_id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('library_id', sa.UUID(), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=True),
    sa.Column('name', sa.String(length=255), nullable=False),
    sa.Column('entity_type', sa.String(length=64), server_default=sa.text("'person'"), nullable=False),
    sa.Column('aliases', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('summary', sa.Text(), server_default=sa.text("''"), nullable=False),
    sa.Column('speaker_cluster_id', sa.String(length=128), nullable=True),
    sa.Column('face_cluster_id', sa.String(length=128), nullable=True),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['library_id'], ['libraries.id'], name=op.f('fk_canonical_entities_library_id_libraries'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_canonical_entities_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('entity_id', name=op.f('pk_canonical_entities'))
    )
    op.create_index(op.f('ix_canonical_entities_face_cluster_id'), 'canonical_entities', ['face_cluster_id'], unique=False)
    op.create_index(op.f('ix_canonical_entities_library_id'), 'canonical_entities', ['library_id'], unique=False)
    op.create_index(op.f('ix_canonical_entities_name'), 'canonical_entities', ['name'], unique=False)
    op.create_index(op.f('ix_canonical_entities_speaker_cluster_id'), 'canonical_entities', ['speaker_cluster_id'], unique=False)
    op.create_index(op.f('ix_canonical_entities_video_id'), 'canonical_entities', ['video_id'], unique=False)
    op.create_table('chapters',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('chapter_idx', sa.Integer(), nullable=False),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('title', sa.String(length=255), nullable=True),
    sa.Column('summary', sa.Text(), server_default=sa.text("''"), nullable=False),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_chapters_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_chapters'))
    )
    op.create_index('ix_chapters_span_gist', 'chapters', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_chapters_video_id'), 'chapters', ['video_id'], unique=False)
    op.create_table('chunk_state',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('chunk_idx', sa.Integer(), nullable=False),
    sa.Column('start_ms', sa.BigInteger(), nullable=True),
    sa.Column('end_ms', sa.BigInteger(), nullable=True),
    sa.Column('stage', sa.String(length=64), nullable=False),
    sa.Column('stage_version', sa.String(length=64), server_default=sa.text("'1'"), nullable=False),
    sa.Column('status', sa.String(length=32), server_default=sa.text("'pending'"), nullable=False),
    sa.Column('priority', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('retries', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('max_retries', sa.Integer(), server_default=sa.text('3'), nullable=False),
    sa.Column('worker_id', sa.String(length=128), nullable=True),
    sa.Column('claimed_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('error', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_chunk_state_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_chunk_state')),
    sa.UniqueConstraint('video_id', 'chunk_idx', 'stage', 'stage_version', name='uq_chunk_state_video_chunk_stage_ver')
    )
    op.create_index('ix_chunk_state_queue', 'chunk_state', ['stage', 'status', sa.literal_column('priority DESC'), sa.literal_column('created_at ASC')], unique=False)
    op.create_index(op.f('ix_chunk_state_video_id'), 'chunk_state', ['video_id'], unique=False)
    op.create_table('emotion_spans',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('emotion', sa.String(length=64), nullable=False),
    sa.Column('modality', sa.String(length=32), server_default=sa.text("'audio'"), nullable=False),
    sa.Column('scores', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('speaker_cluster_id', sa.String(length=128), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_emotion_spans_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_emotion_spans'))
    )
    op.create_index(op.f('ix_emotion_spans_emotion'), 'emotion_spans', ['emotion'], unique=False)
    op.create_index('ix_emotion_spans_span_gist', 'emotion_spans', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_emotion_spans_video_id'), 'emotion_spans', ['video_id'], unique=False)
    op.create_table('eval_queries',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('library_id', sa.UUID(), nullable=True),
    sa.Column('video_id', sa.UUID(), nullable=True),
    sa.Column('external_query_id', sa.String(length=128), nullable=True),
    sa.Column('query_text', sa.Text(), nullable=False),
    sa.Column('gt_span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('modalities', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('domain', sa.String(length=64), nullable=True),
    sa.Column('language', sa.String(length=32), nullable=True),
    sa.Column('notes', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['library_id'], ['libraries.id'], name=op.f('fk_eval_queries_library_id_libraries'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_eval_queries_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_eval_queries'))
    )
    op.create_index(op.f('ix_eval_queries_external_query_id'), 'eval_queries', ['external_query_id'], unique=False)
    op.create_index('ix_eval_queries_gt_span_gist', 'eval_queries', ['gt_span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_eval_queries_library_id'), 'eval_queries', ['library_id'], unique=False)
    op.create_index(op.f('ix_eval_queries_video_id'), 'eval_queries', ['video_id'], unique=False)
    op.create_table('model_runs',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('library_id', sa.UUID(), nullable=True),
    sa.Column('video_id', sa.UUID(), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('stage', sa.String(length=64), nullable=False),
    sa.Column('model_name', sa.String(length=255), nullable=False),
    sa.Column('model_version', sa.String(length=64), nullable=True),
    sa.Column('status', sa.String(length=32), server_default=sa.text("'success'"), nullable=False),
    sa.Column('duration_ms', sa.Integer(), nullable=True),
    sa.Column('input_tokens', sa.Integer(), nullable=True),
    sa.Column('output_tokens', sa.Integer(), nullable=True),
    sa.Column('params', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('metrics', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('error', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['library_id'], ['libraries.id'], name=op.f('fk_model_runs_library_id_libraries'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_model_runs_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_model_runs'))
    )
    op.create_index(op.f('ix_model_runs_library_id'), 'model_runs', ['library_id'], unique=False)
    op.create_index(op.f('ix_model_runs_stage'), 'model_runs', ['stage'], unique=False)
    op.create_index(op.f('ix_model_runs_video_id'), 'model_runs', ['video_id'], unique=False)
    op.create_table('ocr_spans',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('kind', sa.String(length=64), server_default=sa.text("'scene_text'"), nullable=False),
    sa.Column('text', sa.Text(), nullable=False),
    sa.Column('bbox', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('language', sa.String(length=32), nullable=True),
    sa.Column('keyframe_key', sa.Text(), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_ocr_spans_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_ocr_spans'))
    )
    op.create_index('ix_ocr_spans_span_gist', 'ocr_spans', ['span'], unique=False, postgresql_using='gist')
    op.create_index('ix_ocr_spans_text_trgm', 'ocr_spans', ['text'], unique=False, postgresql_using='gin', postgresql_ops={'text': 'gin_trgm_ops'})
    op.create_index(op.f('ix_ocr_spans_video_id'), 'ocr_spans', ['video_id'], unique=False)
    op.create_index('ix_ocr_spans_video_kind', 'ocr_spans', ['video_id', 'kind'], unique=False)
    op.create_table('shots',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('shot_idx', sa.Integer(), nullable=False),
    sa.Column('keyframe_key', sa.Text(), nullable=True),
    sa.Column('transition_type', sa.String(length=32), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_shots_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_shots'))
    )
    op.create_index('ix_shots_span_gist', 'shots', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_shots_video_id'), 'shots', ['video_id'], unique=False)
    op.create_table('face_tracks',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('canonical_entity_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('track_idx', sa.Integer(), nullable=True),
    sa.Column('face_cluster_id', sa.String(length=128), nullable=True),
    sa.Column('representative_box', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('trajectory', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('thumbnail_key', sa.Text(), nullable=True),
    sa.Column('embedding_ref', sa.String(length=255), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['canonical_entity_id'], ['canonical_entities.entity_id'], name=op.f('fk_face_tracks_canonical_entity_id_canonical_entities'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_face_tracks_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_face_tracks'))
    )
    op.create_index(op.f('ix_face_tracks_canonical_entity_id'), 'face_tracks', ['canonical_entity_id'], unique=False)
    op.create_index(op.f('ix_face_tracks_face_cluster_id'), 'face_tracks', ['face_cluster_id'], unique=False)
    op.create_index('ix_face_tracks_span_gist', 'face_tracks', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_face_tracks_video_id'), 'face_tracks', ['video_id'], unique=False)
    op.create_table('object_tracks',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('canonical_entity_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('track_idx', sa.Integer(), nullable=True),
    sa.Column('label', sa.String(length=128), nullable=False),
    sa.Column('representative_box', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('trajectory', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['canonical_entity_id'], ['canonical_entities.entity_id'], name=op.f('fk_object_tracks_canonical_entity_id_canonical_entities'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_object_tracks_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_object_tracks'))
    )
    op.create_index(op.f('ix_object_tracks_canonical_entity_id'), 'object_tracks', ['canonical_entity_id'], unique=False)
    op.create_index(op.f('ix_object_tracks_label'), 'object_tracks', ['label'], unique=False)
    op.create_index('ix_object_tracks_span_gist', 'object_tracks', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_object_tracks_video_id'), 'object_tracks', ['video_id'], unique=False)
    op.create_table('scenes',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('chapter_id', sa.UUID(), nullable=True),
    sa.Column('scene_idx', sa.Integer(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('title', sa.String(length=255), nullable=True),
    sa.Column('summary', sa.Text(), server_default=sa.text("''"), nullable=False),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['chapter_id'], ['chapters.id'], name=op.f('fk_scenes_chapter_id_chapters'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_scenes_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_scenes'))
    )
    op.create_index(op.f('ix_scenes_chapter_id'), 'scenes', ['chapter_id'], unique=False)
    op.create_index('ix_scenes_span_gist', 'scenes', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_scenes_video_id'), 'scenes', ['video_id'], unique=False)
    op.create_table('voices',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('canonical_entity_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('speaker_cluster_id', sa.String(length=128), nullable=False),
    sa.Column('display_name', sa.String(length=255), nullable=True),
    sa.Column('sample_audio_key', sa.Text(), nullable=True),
    sa.Column('embedding_ref', sa.String(length=255), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['canonical_entity_id'], ['canonical_entities.entity_id'], name=op.f('fk_voices_canonical_entity_id_canonical_entities'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_voices_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_voices'))
    )
    op.create_index(op.f('ix_voices_canonical_entity_id'), 'voices', ['canonical_entity_id'], unique=False)
    op.create_index('ix_voices_span_gist', 'voices', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_voices_speaker_cluster_id'), 'voices', ['speaker_cluster_id'], unique=False)
    op.create_index(op.f('ix_voices_video_id'), 'voices', ['video_id'], unique=False)
    op.create_table('events',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('shot_id', sa.UUID(), nullable=True),
    sa.Column('scene_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('event_idx', sa.Integer(), nullable=True),
    sa.Column('is_idle', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('keyframe_keys', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('caption_json', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('combined_text', sa.Text(), server_default=sa.text("''"), nullable=False),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['scene_id'], ['scenes.id'], name=op.f('fk_events_scene_id_scenes'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['shot_id'], ['shots.id'], name=op.f('fk_events_shot_id_shots'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_events_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_events'))
    )
    op.create_index('ix_events_combined_text_trgm', 'events', ['combined_text'], unique=False, postgresql_using='gin', postgresql_ops={'combined_text': 'gin_trgm_ops'})
    op.create_index(op.f('ix_events_scene_id'), 'events', ['scene_id'], unique=False)
    op.create_index(op.f('ix_events_shot_id'), 'events', ['shot_id'], unique=False)
    op.create_index('ix_events_span_gist', 'events', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_events_video_id'), 'events', ['video_id'], unique=False)
    op.create_table('speaker_turns',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('voice_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('speaker_cluster_id', sa.String(length=128), nullable=False),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_speaker_turns_video_id_videos'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['voice_id'], ['voices.id'], name=op.f('fk_speaker_turns_voice_id_voices'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_speaker_turns'))
    )
    op.create_index('ix_speaker_turns_span_gist', 'speaker_turns', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_speaker_turns_speaker_cluster_id'), 'speaker_turns', ['speaker_cluster_id'], unique=False)
    op.create_index(op.f('ix_speaker_turns_video_id'), 'speaker_turns', ['video_id'], unique=False)
    op.create_index(op.f('ix_speaker_turns_voice_id'), 'speaker_turns', ['voice_id'], unique=False)
    op.create_table('transcript_segments',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('voice_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('segment_idx', sa.Integer(), nullable=False),
    sa.Column('text', sa.Text(), nullable=False),
    sa.Column('language', sa.String(length=32), nullable=True),
    sa.Column('speaker_label', sa.String(length=128), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('text_tsv', postgresql.TSVECTOR(), sa.Computed("to_tsvector('simple', coalesce(text, ''))", persisted=True), nullable=False),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_transcript_segments_video_id_videos'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['voice_id'], ['voices.id'], name=op.f('fk_transcript_segments_voice_id_voices'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_transcript_segments'))
    )
    op.create_index('ix_transcript_segments_span_gist', 'transcript_segments', ['span'], unique=False, postgresql_using='gist')
    op.create_index('ix_transcript_segments_text_tsv', 'transcript_segments', ['text_tsv'], unique=False, postgresql_using='gin')
    op.create_index(op.f('ix_transcript_segments_video_id'), 'transcript_segments', ['video_id'], unique=False)
    op.create_index(op.f('ix_transcript_segments_voice_id'), 'transcript_segments', ['voice_id'], unique=False)
    op.create_table('appearances',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('entity_id', sa.UUID(), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('event_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('modality', sa.String(length=32), server_default=sa.text("'vision'"), nullable=False),
    sa.Column('face_track_id', sa.UUID(), nullable=True),
    sa.Column('object_track_id', sa.UUID(), nullable=True),
    sa.Column('speaker_turn_id', sa.UUID(), nullable=True),
    sa.Column('bbox', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['entity_id'], ['canonical_entities.entity_id'], name=op.f('fk_appearances_entity_id_canonical_entities'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['event_id'], ['events.id'], name=op.f('fk_appearances_event_id_events'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['face_track_id'], ['face_tracks.id'], name=op.f('fk_appearances_face_track_id_face_tracks'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['object_track_id'], ['object_tracks.id'], name=op.f('fk_appearances_object_track_id_object_tracks'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['speaker_turn_id'], ['speaker_turns.id'], name=op.f('fk_appearances_speaker_turn_id_speaker_turns'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_appearances_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_appearances'))
    )
    op.create_index(op.f('ix_appearances_entity_id'), 'appearances', ['entity_id'], unique=False)
    op.create_index(op.f('ix_appearances_event_id'), 'appearances', ['event_id'], unique=False)
    op.create_index('ix_appearances_span_gist', 'appearances', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_appearances_video_id'), 'appearances', ['video_id'], unique=False)
    op.create_table('entity_event_captions',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('entity_id', sa.UUID(), nullable=False),
    sa.Column('event_id', sa.UUID(), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=True),
    sa.Column('focused_caption', sa.Text(), nullable=False),
    sa.Column('bbox', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['entity_id'], ['canonical_entities.entity_id'], name=op.f('fk_entity_event_captions_entity_id_canonical_entities'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['event_id'], ['events.id'], name=op.f('fk_entity_event_captions_event_id_events'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_entity_event_captions_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_entity_event_captions')),
    sa.UniqueConstraint('entity_id', 'event_id', name='uq_entity_event_captions_entity_event')
    )
    op.create_index(op.f('ix_entity_event_captions_entity_id'), 'entity_event_captions', ['entity_id'], unique=False)
    op.create_index(op.f('ix_entity_event_captions_event_id'), 'entity_event_captions', ['event_id'], unique=False)
    op.create_index(op.f('ix_entity_event_captions_video_id'), 'entity_event_captions', ['video_id'], unique=False)
    op.create_table('feedback',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('library_id', sa.UUID(), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=True),
    sa.Column('event_id', sa.UUID(), nullable=True),
    sa.Column('query_text', sa.Text(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=True),
    sa.Column('rating', sa.SmallInteger(), nullable=False),
    sa.Column('label', sa.String(length=64), nullable=True),
    sa.Column('comment', sa.Text(), nullable=True),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['event_id'], ['events.id'], name=op.f('fk_feedback_event_id_events'), ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['library_id'], ['libraries.id'], name=op.f('fk_feedback_library_id_libraries'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_feedback_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_feedback'))
    )
    op.create_index(op.f('ix_feedback_event_id'), 'feedback', ['event_id'], unique=False)
    op.create_index(op.f('ix_feedback_library_id'), 'feedback', ['library_id'], unique=False)
    op.create_index('ix_feedback_span_gist', 'feedback', ['span'], unique=False, postgresql_using='gist')
    op.create_index(op.f('ix_feedback_video_id'), 'feedback', ['video_id'], unique=False)
    op.create_table('links',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=True),
    sa.Column('src_event_id', sa.UUID(), nullable=False),
    sa.Column('dst_event_id', sa.UUID(), nullable=False),
    sa.Column('link_type', sa.String(length=64), nullable=False),
    sa.Column('evidence', sa.Text(), server_default=sa.text("''"), nullable=False),
    sa.Column('confidence', sa.Float(), server_default=sa.text('1.0'), nullable=False),
    sa.Column('metadata', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['dst_event_id'], ['events.id'], name=op.f('fk_links_dst_event_id_events'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['src_event_id'], ['events.id'], name=op.f('fk_links_src_event_id_events'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_links_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_links')),
    sa.UniqueConstraint('src_event_id', 'dst_event_id', 'link_type', name='uq_links_src_dst_type')
    )
    op.create_index(op.f('ix_links_dst_event_id'), 'links', ['dst_event_id'], unique=False)
    op.create_index(op.f('ix_links_link_type'), 'links', ['link_type'], unique=False)
    op.create_index(op.f('ix_links_src_event_id'), 'links', ['src_event_id'], unique=False)
    op.create_index(op.f('ix_links_video_id'), 'links', ['video_id'], unique=False)
    op.create_table('words',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('video_id', sa.UUID(), nullable=False),
    sa.Column('segment_id', sa.UUID(), nullable=True),
    sa.Column('span', postgresql.INT8RANGE(), nullable=False),
    sa.Column('word_idx', sa.Integer(), nullable=False),
    sa.Column('text', sa.Text(), nullable=False),
    sa.Column('normalized_text', sa.Text(), nullable=True),
    sa.Column('speaker_label', sa.String(length=128), nullable=True),
    sa.Column('confidence', sa.Float(), nullable=True),
    sa.Column('tsv', postgresql.TSVECTOR(), sa.Computed("to_tsvector('simple', coalesce(text, ''))", persisted=True), nullable=False),
    sa.Column('chunk_idx', sa.Integer(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['segment_id'], ['transcript_segments.id'], name=op.f('fk_words_segment_id_transcript_segments'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['video_id'], ['videos.id'], name=op.f('fk_words_video_id_videos'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_words'))
    )
    op.create_index(op.f('ix_words_segment_id'), 'words', ['segment_id'], unique=False)
    op.create_index('ix_words_span_gist', 'words', ['span'], unique=False, postgresql_using='gist')
    op.create_index('ix_words_text_trgm', 'words', ['text'], unique=False, postgresql_using='gin', postgresql_ops={'text': 'gin_trgm_ops'})
    op.create_index('ix_words_tsv', 'words', ['tsv'], unique=False, postgresql_using='gin')
    op.create_index(op.f('ix_words_video_id'), 'words', ['video_id'], unique=False)
    # ### end Alembic commands ###


def downgrade() -> None:
    # ### commands auto generated by Alembic - please adjust! ###
    op.drop_index(op.f('ix_words_video_id'), table_name='words')
    op.drop_index('ix_words_tsv', table_name='words', postgresql_using='gin')
    op.drop_index('ix_words_text_trgm', table_name='words', postgresql_using='gin', postgresql_ops={'text': 'gin_trgm_ops'})
    op.drop_index('ix_words_span_gist', table_name='words', postgresql_using='gist')
    op.drop_index(op.f('ix_words_segment_id'), table_name='words')
    op.drop_table('words')
    op.drop_index(op.f('ix_links_video_id'), table_name='links')
    op.drop_index(op.f('ix_links_src_event_id'), table_name='links')
    op.drop_index(op.f('ix_links_link_type'), table_name='links')
    op.drop_index(op.f('ix_links_dst_event_id'), table_name='links')
    op.drop_table('links')
    op.drop_index(op.f('ix_feedback_video_id'), table_name='feedback')
    op.drop_index('ix_feedback_span_gist', table_name='feedback', postgresql_using='gist')
    op.drop_index(op.f('ix_feedback_library_id'), table_name='feedback')
    op.drop_index(op.f('ix_feedback_event_id'), table_name='feedback')
    op.drop_table('feedback')
    op.drop_index(op.f('ix_entity_event_captions_video_id'), table_name='entity_event_captions')
    op.drop_index(op.f('ix_entity_event_captions_event_id'), table_name='entity_event_captions')
    op.drop_index(op.f('ix_entity_event_captions_entity_id'), table_name='entity_event_captions')
    op.drop_table('entity_event_captions')
    op.drop_index(op.f('ix_appearances_video_id'), table_name='appearances')
    op.drop_index('ix_appearances_span_gist', table_name='appearances', postgresql_using='gist')
    op.drop_index(op.f('ix_appearances_event_id'), table_name='appearances')
    op.drop_index(op.f('ix_appearances_entity_id'), table_name='appearances')
    op.drop_table('appearances')
    op.drop_index(op.f('ix_transcript_segments_voice_id'), table_name='transcript_segments')
    op.drop_index(op.f('ix_transcript_segments_video_id'), table_name='transcript_segments')
    op.drop_index('ix_transcript_segments_text_tsv', table_name='transcript_segments', postgresql_using='gin')
    op.drop_index('ix_transcript_segments_span_gist', table_name='transcript_segments', postgresql_using='gist')
    op.drop_table('transcript_segments')
    op.drop_index(op.f('ix_speaker_turns_voice_id'), table_name='speaker_turns')
    op.drop_index(op.f('ix_speaker_turns_video_id'), table_name='speaker_turns')
    op.drop_index(op.f('ix_speaker_turns_speaker_cluster_id'), table_name='speaker_turns')
    op.drop_index('ix_speaker_turns_span_gist', table_name='speaker_turns', postgresql_using='gist')
    op.drop_table('speaker_turns')
    op.drop_index(op.f('ix_events_video_id'), table_name='events')
    op.drop_index('ix_events_span_gist', table_name='events', postgresql_using='gist')
    op.drop_index(op.f('ix_events_shot_id'), table_name='events')
    op.drop_index(op.f('ix_events_scene_id'), table_name='events')
    op.drop_index('ix_events_combined_text_trgm', table_name='events', postgresql_using='gin', postgresql_ops={'combined_text': 'gin_trgm_ops'})
    op.drop_table('events')
    op.drop_index(op.f('ix_voices_video_id'), table_name='voices')
    op.drop_index(op.f('ix_voices_speaker_cluster_id'), table_name='voices')
    op.drop_index('ix_voices_span_gist', table_name='voices', postgresql_using='gist')
    op.drop_index(op.f('ix_voices_canonical_entity_id'), table_name='voices')
    op.drop_table('voices')
    op.drop_index(op.f('ix_scenes_video_id'), table_name='scenes')
    op.drop_index('ix_scenes_span_gist', table_name='scenes', postgresql_using='gist')
    op.drop_index(op.f('ix_scenes_chapter_id'), table_name='scenes')
    op.drop_table('scenes')
    op.drop_index(op.f('ix_object_tracks_video_id'), table_name='object_tracks')
    op.drop_index('ix_object_tracks_span_gist', table_name='object_tracks', postgresql_using='gist')
    op.drop_index(op.f('ix_object_tracks_label'), table_name='object_tracks')
    op.drop_index(op.f('ix_object_tracks_canonical_entity_id'), table_name='object_tracks')
    op.drop_table('object_tracks')
    op.drop_index(op.f('ix_face_tracks_video_id'), table_name='face_tracks')
    op.drop_index('ix_face_tracks_span_gist', table_name='face_tracks', postgresql_using='gist')
    op.drop_index(op.f('ix_face_tracks_face_cluster_id'), table_name='face_tracks')
    op.drop_index(op.f('ix_face_tracks_canonical_entity_id'), table_name='face_tracks')
    op.drop_table('face_tracks')
    op.drop_index(op.f('ix_shots_video_id'), table_name='shots')
    op.drop_index('ix_shots_span_gist', table_name='shots', postgresql_using='gist')
    op.drop_table('shots')
    op.drop_index('ix_ocr_spans_video_kind', table_name='ocr_spans')
    op.drop_index(op.f('ix_ocr_spans_video_id'), table_name='ocr_spans')
    op.drop_index('ix_ocr_spans_text_trgm', table_name='ocr_spans', postgresql_using='gin', postgresql_ops={'text': 'gin_trgm_ops'})
    op.drop_index('ix_ocr_spans_span_gist', table_name='ocr_spans', postgresql_using='gist')
    op.drop_table('ocr_spans')
    op.drop_index(op.f('ix_model_runs_video_id'), table_name='model_runs')
    op.drop_index(op.f('ix_model_runs_stage'), table_name='model_runs')
    op.drop_index(op.f('ix_model_runs_library_id'), table_name='model_runs')
    op.drop_table('model_runs')
    op.drop_index(op.f('ix_eval_queries_video_id'), table_name='eval_queries')
    op.drop_index(op.f('ix_eval_queries_library_id'), table_name='eval_queries')
    op.drop_index('ix_eval_queries_gt_span_gist', table_name='eval_queries', postgresql_using='gist')
    op.drop_index(op.f('ix_eval_queries_external_query_id'), table_name='eval_queries')
    op.drop_table('eval_queries')
    op.drop_index(op.f('ix_emotion_spans_video_id'), table_name='emotion_spans')
    op.drop_index('ix_emotion_spans_span_gist', table_name='emotion_spans', postgresql_using='gist')
    op.drop_index(op.f('ix_emotion_spans_emotion'), table_name='emotion_spans')
    op.drop_table('emotion_spans')
    op.drop_index(op.f('ix_chunk_state_video_id'), table_name='chunk_state')
    op.drop_index('ix_chunk_state_queue', table_name='chunk_state')
    op.drop_table('chunk_state')
    op.drop_index(op.f('ix_chapters_video_id'), table_name='chapters')
    op.drop_index('ix_chapters_span_gist', table_name='chapters', postgresql_using='gist')
    op.drop_table('chapters')
    op.drop_index(op.f('ix_canonical_entities_video_id'), table_name='canonical_entities')
    op.drop_index(op.f('ix_canonical_entities_speaker_cluster_id'), table_name='canonical_entities')
    op.drop_index(op.f('ix_canonical_entities_name'), table_name='canonical_entities')
    op.drop_index(op.f('ix_canonical_entities_library_id'), table_name='canonical_entities')
    op.drop_index(op.f('ix_canonical_entities_face_cluster_id'), table_name='canonical_entities')
    op.drop_table('canonical_entities')
    op.drop_index(op.f('ix_audio_tags_video_id'), table_name='audio_tags')
    op.drop_index('ix_audio_tags_span_gist', table_name='audio_tags', postgresql_using='gist')
    op.drop_index(op.f('ix_audio_tags_label'), table_name='audio_tags')
    op.drop_table('audio_tags')
    op.drop_index(op.f('ix_videos_library_id'), table_name='videos')
    op.drop_index(op.f('ix_videos_content_hash'), table_name='videos')
    op.drop_table('videos')
    op.drop_table('libraries')
