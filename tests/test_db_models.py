from __future__ import annotations

import uuid

import pytest
from sqlalchemy import Index
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import INT8RANGE, JSONB, TSVECTOR
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateIndex, CreateTable

from packages.core.db import (
    Appearance,
    AudioTag,
    Base,
    CanonicalEntity,
    Chapter,
    ChunkState,
    EmotionSpan,
    EntityEventCaption,
    EvalQuery,
    Event,
    EventLink,
    FaceTrack,
    Feedback,
    Library,
    ModelRun,
    ObjectTrack,
    OcrSpan,
    Scene,
    Shot,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    Word,
    ms_range,
)

TIMELINE_TABLES = {
    "shots",
    "events",
    "transcript_segments",
    "words",
    "speaker_turns",
    "voices",
    "ocr_spans",
    "face_tracks",
    "object_tracks",
    "audio_tags",
    "emotion_spans",
}

EXPECTED_TABLES = (
    {
        "libraries",
        "videos",
        "chunk_state",
        "model_runs",
        "feedback",
        "eval_queries",
        "canonical_entities",
        "entity_event_captions",
        "appearances",
        "scenes",
        "chapters",
        "links",
    }
    | TIMELINE_TABLES
)


def _has_gist_index_on(table_name: str, column_name: str) -> bool:
    table = Base.metadata.tables[table_name]
    for idx in table.indexes:
        if idx.dialect_options["postgresql"].get("using") == "gist" and [
            c.name for c in idx.columns
        ] == [column_name]:
            return True
    return False


def _find_index(table_name: str, index_name: str) -> Index:
    table = Base.metadata.tables[table_name]
    for idx in table.indexes:
        if idx.name == index_name:
            return idx
    raise AssertionError(f"Index {index_name!r} not found on table {table_name!r}")


def test_all_expected_tables_registered() -> None:
    configure_mappers()
    assert issubclass(Base, AsyncAttrs)
    assert EXPECTED_TABLES.issubset(Base.metadata.tables.keys())


def test_timeline_and_hierarchy_tables_have_int8range_span_and_gist_index() -> None:
    tables_with_required_span = TIMELINE_TABLES | {"scenes", "chapters", "appearances"}
    for table_name in sorted(tables_with_required_span):
        table = Base.metadata.tables[table_name]
        assert "span" in table.c, f"{table_name} missing span column"
        assert isinstance(table.c.span.type, INT8RANGE), f"{table_name}.span is not INT8RANGE"
        assert table.c.span.nullable is False, f"{table_name}.span must be NOT NULL"
        assert _has_gist_index_on(table_name, "span"), f"{table_name} missing GiST index on span"

    assert _has_gist_index_on("eval_queries", "gt_span")
    assert _has_gist_index_on("feedback", "span")


def test_core_table_columns() -> None:
    libraries = Base.metadata.tables["libraries"]
    assert {"id", "name", "model_manifest", "face_id_enabled"}.issubset(libraries.c.keys())
    assert isinstance(libraries.c.model_manifest.type, JSONB)

    videos = Base.metadata.tables["videos"]
    assert {
        "id",
        "library_id",
        "content_hash",
        "duration_ms",
        "fps",
        "proxy_key",
        "wav_key",
        "sprites_key",
        "modality_flags",
        "global_summary",
    }.issubset(videos.c.keys())
    assert isinstance(videos.c.modality_flags.type, JSONB)

    chunk_state = Base.metadata.tables["chunk_state"]
    assert {
        "id",
        "video_id",
        "chunk_idx",
        "stage",
        "stage_version",
        "status",
        "priority",
        "retries",
        "error",
        "updated_at",
    }.issubset(chunk_state.c.keys())


def test_events_words_ocr_and_haven_columns_and_indexes() -> None:
    events = Base.metadata.tables["events"]
    assert {
        "span",
        "is_idle",
        "keyframe_keys",
        "caption_json",
        "combined_text",
    }.issubset(events.c.keys())
    assert _find_index("events", "ix_events_combined_text_trgm").dialect_options["postgresql"][
        "using"
    ] == "gin"

    words = Base.metadata.tables["words"]
    assert isinstance(words.c.tsv.type, TSVECTOR)
    assert words.c.tsv.computed is not None
    words_tsv_idx = _find_index("words", "ix_words_tsv")
    assert words_tsv_idx.dialect_options["postgresql"]["using"] == "gin"
    words_trgm_idx = _find_index("words", "ix_words_text_trgm")
    assert words_trgm_idx.dialect_options["postgresql"]["using"] == "gin"
    assert words_trgm_idx.dialect_options["postgresql"]["ops"] == {"text": "gin_trgm_ops"}

    ocr_spans = Base.metadata.tables["ocr_spans"]
    assert "kind" in ocr_spans.c
    ocr_trgm_idx = _find_index("ocr_spans", "ix_ocr_spans_text_trgm")
    assert ocr_trgm_idx.dialect_options["postgresql"]["using"] == "gin"
    assert ocr_trgm_idx.dialect_options["postgresql"]["ops"] == {"text": "gin_trgm_ops"}

    canonical_entities = Base.metadata.tables["canonical_entities"]
    assert {"entity_id", "name", "summary", "speaker_cluster_id"}.issubset(
        canonical_entities.c.keys()
    )
    assert [c.name for c in canonical_entities.primary_key.columns] == ["entity_id"]

    entity_event_captions = Base.metadata.tables["entity_event_captions"]
    assert {"entity_id", "event_id", "focused_caption"}.issubset(entity_event_captions.c.keys())

    scenes = Base.metadata.tables["scenes"]
    assert {"span", "summary"}.issubset(scenes.c.keys())

    links = Base.metadata.tables["links"]
    assert {"src_event_id", "dst_event_id", "link_type", "evidence", "confidence"}.issubset(
        links.c.keys()
    )


def test_postgresql_ddl_compilation_succeeds_for_all_tables_and_indexes() -> None:
    pg_dialect = postgresql.dialect()
    for table in Base.metadata.sorted_tables:
        table_ddl = str(CreateTable(table).compile(dialect=pg_dialect))
        assert f"CREATE TABLE {table.name}" in table_ddl
        for index in table.indexes:
            index_ddl = str(CreateIndex(index).compile(dialect=pg_dialect))
            assert f"CREATE INDEX {index.name}" in index_ddl


def test_ms_range_and_model_instantiation() -> None:
    span = ms_range(100, 2500)
    assert span.lower == 100
    assert span.upper == 2500
    assert span.bounds == "[)"

    with pytest.raises(ValueError):
        ms_range(-1, 10)
    with pytest.raises(ValueError):
        ms_range(500, 100)

    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    entity_id = uuid.uuid4()
    event_id_a = uuid.uuid4()
    event_id_b = uuid.uuid4()

    lib = Library(id=lib_id, name="default", model_manifest={"text_dim": 1024}, face_id_enabled=True)
    vid = Video(
        id=vid_id,
        library_id=lib.id,
        content_hash="abc123",
        duration_ms=60_000,
        fps=30.0,
        modality_flags={"has_video": True, "has_audio": True},
    )
    chunk = ChunkState(video_id=vid.id, chunk_idx=0, stage="stage0_proxy", stage_version="1")
    shot = Shot(video_id=vid.id, span=span, shot_idx=0)
    scene = Scene(video_id=vid.id, span=span, summary="Intro scene")
    chapter = Chapter(video_id=vid.id, chapter_idx=0, span=span, title="Chapter 1")
    event = Event(
        id=event_id_a,
        video_id=vid.id,
        shot_id=shot.id,
        scene_id=scene.id,
        span=span,
        is_idle=False,
        keyframe_keys=["kf/0.jpg"],
        caption_json={"summary": "Person enters"},
        combined_text="Person enters",
    )
    seg = TranscriptSegment(video_id=vid.id, span=span, segment_idx=0, text="Hello world")
    word = Word(video_id=vid.id, segment_id=seg.id, span=span, word_idx=0, text="Hello")
    turn = SpeakerTurn(video_id=vid.id, span=span, speaker_cluster_id="spk_0")
    voice = Voice(video_id=vid.id, span=span, speaker_cluster_id="spk_0")
    ocr = OcrSpan(video_id=vid.id, span=span, kind="slide", text="Agenda")
    face = FaceTrack(video_id=vid.id, span=span, face_cluster_id="face_0")
    obj = ObjectTrack(video_id=vid.id, span=span, label="laptop")
    atag = AudioTag(video_id=vid.id, span=span, label="music")
    emo = EmotionSpan(video_id=vid.id, span=span, emotion="neutral")
    entity = CanonicalEntity(
        entity_id=entity_id,
        library_id=lib.id,
        video_id=vid.id,
        name="Alice",
        summary="Speaker",
        speaker_cluster_id="spk_0",
    )
    eec = EntityEventCaption(
        entity_id=entity.entity_id,
        event_id=event.id,
        video_id=vid.id,
        focused_caption="Alice enters the room",
    )
    app_row = Appearance(entity_id=entity.entity_id, video_id=vid.id, event_id=event.id, span=span)
    link = EventLink(
        video_id=vid.id,
        src_event_id=event_id_a,
        dst_event_id=event_id_b,
        link_type="temporal",
        evidence="Immediate continuation",
        confidence=0.95,
    )
    run = ModelRun(library_id=lib.id, video_id=vid.id, stage="asr", model_name="large-v3-turbo")
    fb = Feedback(library_id=lib.id, video_id=vid.id, event_id=event.id, rating=1)
    eq = EvalQuery(library_id=lib.id, video_id=vid.id, query_text="Who enters?", gt_span=span)

    assert all(
        obj_inst is not None
        for obj_inst in (
            lib,
            vid,
            chunk,
            shot,
            scene,
            chapter,
            event,
            seg,
            word,
            turn,
            voice,
            ocr,
            face,
            obj,
            atag,
            emo,
            entity,
            eec,
            app_row,
            link,
            run,
            fb,
            eq,
        )
    )
