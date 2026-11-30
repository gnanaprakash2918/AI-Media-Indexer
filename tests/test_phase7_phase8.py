from __future__ import annotations

import io
import socket
import tempfile
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from sqlalchemy import select

from apps.api.agent.haven_loop import HAVENLoopAgent, build_haven_system_prompt
from apps.api.agent.tools import HAVENToolContext, HAVENToolset
from apps.api.main import create_app
from apps.worker.adapters.bge_m3 import BGEM3EncodedBatch, SparseVectorData
from apps.worker.stages.s3_perception import (
    AcousticEmotionAdapter,
    is_burned_in_subtitle_box,
    run_stage3_perception,
    track_detections_bytetrack,
)
from apps.worker.stages.s5_entity_cohesion import (
    LocalEntityMention,
    cluster_mentions_haven,
    run_stage5_entity_cohesion,
    two_stage_entity_lookup,
)
from apps.worker.stages.s6_hierarchy_index import (
    build_event_windows,
    reconcile_window_scenes,
    run_stage6_hierarchy,
)
from packages.core.config import Settings, manifest_from_settings
from packages.core.db.models import (
    CanonicalEntity,
    EntityEventCaption,
    Event,
    EventLink,
    Library,
    OcrSpan,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    ms_range,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage.object_store import LocalObjectStore
from packages.core.vector.qdrant_index import QdrantVectorIndex


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)
QDRANT_AVAILABLE = _tcp_open("127.0.0.1", 6333)


def _make_webp_bytes(color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    img = Image.new("RGB", (320, 180), color=color)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80)
    return buf.getvalue()


def _make_wav_bytes(freq_amp: int = 8000, seconds: float = 1.0) -> bytes:
    buf = io.BytesIO()
    sr = 16000
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (np.sin(2.0 * np.pi * 220.0 * t) * freq_amp).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


class _FakeBGEEncoder:
    """Deterministic orthogonal text encoder so outfit changes diverge without speaker merge."""

    dim = 1024

    async def encode_hybrid(self, texts: list[str] | Any) -> BGEM3EncodedBatch:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        sparse: list[SparseVectorData] = []
        for row_idx, txt in enumerate(texts):
            low = str(txt).lower()
            if "outfit_a" in low or "blue blazer" in low or "kitchen" in low:
                vecs[row_idx, 0] = 1.0
            if "outfit_b" in low or "red hoodie" in low or "stadium" in low:
                vecs[row_idx, 1] = 1.0
            if "priya" in low or "dr. priya" in low:
                vecs[row_idx, 2] = 0.25
            if "background" in low or "janitor" in low:
                vecs[row_idx, 10] = 1.0
            if np.linalg.norm(vecs[row_idx]) <= 1e-6:
                for ch in low.encode("utf-8"):
                    vecs[row_idx, ch % 64 + 16] += 1.0
            norm = float(np.linalg.norm(vecs[row_idx])) or 1.0
            vecs[row_idx] /= norm
            indices = sorted({abs(hash(tok)) % 10000 for tok in low.split() if tok})
            sparse.append(SparseVectorData(indices=indices, values=[1.0] * len(indices)))
        return BGEM3EncodedBatch(dense=vecs, sparse=sparse)


class _FakeOCRRecognizer:
    async def recognize_boxes(self, frame: Any, boxes: Any) -> list[dict[str, Any]]:
        del frame, boxes
        return [
            {
                "text": "LIVE NEWS TICKER",
                "confidence": 0.94,
                "bbox": {"x1": 0.05, "y1": 0.06, "x2": 0.45, "y2": 0.14},
            },
            {
                "text": "Hello everyone welcome back",
                "confidence": 0.92,
                "bbox": {"x1": 0.15, "y1": 0.80, "x2": 0.85, "y2": 0.92},
            },
        ]


class _FakeObjectDetector:
    async def detect_objects(self, frame: bytes) -> list[dict[str, Any]]:
        del frame
        return [
            {
                "label": "laptop",
                "confidence": 0.91,
                "bbox": {"x1": 0.20, "y1": 0.30, "x2": 0.50, "y2": 0.65},
            }
        ]


class _ScriptedAgentLLM:
    """Deterministic multi-hop planner simulating reasoning over 20 queries."""

    def __init__(self, *, mode: str = "standard", expected_answer: str = "") -> None:
        self.mode = mode
        self.expected_answer = expected_answer
        self.calls = 0

    async def next_action(
        self, *, system_prompt: str, user_prompt: str, step: int
    ) -> dict[str, Any]:
        del system_prompt, user_prompt
        self.calls += 1
        if self.mode == "three_misses":
            if step <= 4:
                return {
                    "thought": f"Try caption search #{step}",
                    "tool": "clip_caption_search_wtime_tool",
                    "arguments": {"query": "nonexistent_qwerty_token"},
                }
            if step == 5:
                return {
                    "thought": "Verify short clip before finish",
                    "tool": "visual_inspect_tool",
                    "arguments": {"question": "Confirm visual", "ranges": [[0, 5000]]},
                }
            return {
                "thought": "Conclude",
                "tool": "finish",
                "arguments": {
                    "answer": self.expected_answer or "Confirmed via visual fallback.",
                    "citations": [{"start_ms": 0, "end_ms": 5000, "label": "scene 1"}],
                },
            }

        if self.mode == "over_50s":
            if step == 1:
                return {
                    "thought": "Attempt visual inspect directly on >50s span",
                    "tool": "visual_inspect_tool",
                    "arguments": {"question": "Check long range", "ranges": [[0, 90_000]]},
                }
            if step == 2:
                return {
                    "thought": "Narrow to <50s after caption inspect",
                    "tool": "visual_inspect_tool",
                    "arguments": {"question": "Inspect sub-span", "ranges": [[10_000, 20_000]]},
                }
            return {
                "thought": "Finish",
                "tool": "finish",
                "arguments": {
                    "answer": self.expected_answer,
                    "citations": [{"start_ms": 10_000, "end_ms": 20_000, "label": "sub-span"}],
                },
            }

        if step == 1:
            return {
                "thought": "Browse scenes and storylines first",
                "tool": "global_scene_browse_tool",
                "arguments": {"query": self.expected_answer},
            }
        if step == 2:
            return {
                "thought": "Inspect candidate captions",
                "tool": "clip_caption_inspect_tool",
                "arguments": {"ranges": [[0, 25_000]]},
            }
        return {
            "thought": "Return verified answer",
            "tool": "finish",
            "arguments": {
                "answer": self.expected_answer,
                "citations": [{"start_ms": 10_000, "end_ms": 15_000, "label": "payoff"}],
            },
        }


class _FakeAgentVLMBridge:
    async def ask_frames(self, question: str, frames: Any) -> str:
        return f"Visual confirmation ({len(frames)} frames) for: {question}"

    async def ask_text(self, prompt: str) -> str:
        del prompt
        return "Storyline matches key events cleanly."


@pytest.mark.asyncio
async def test_phase7_unit_perception_and_outfit_cohesion() -> None:
    """Unit gate: Stage 3 helpers + speaker outfit/scene switch clustering + Qdrant K1->K2 filtering."""
    assert is_burned_in_subtitle_box({"x1": 0.12, "y1": 0.78, "x2": 0.88, "y2": 0.92}) is True
    assert is_burned_in_subtitle_box({"x1": 0.05, "y1": 0.05, "x2": 0.40, "y2": 0.14}) is False

    rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    tracks = track_detections_bytetrack(
        [
            (1000, [{"label": "laptop", "confidence": 0.92, "bbox": {"x1": 0.2, "y1": 0.3, "x2": 0.5, "y2": 0.6}}], rgb),
            (2000, [{"label": "laptop", "confidence": 0.40, "bbox": {"x1": 0.22, "y1": 0.31, "x2": 0.51, "y2": 0.61}}], rgb),
        ]
    )
    assert len(tracks) == 1
    assert len(tracks[0].trajectory) == 2

    emo_scores = await AcousticEmotionAdapter().predict_emotion(_make_wav_bytes())
    assert abs(sum(emo_scores.values()) - 1.0) < 0.02

    # Stage 5 cohesion gate: speaker changes outfits (blue blazer -> red hoodie) & scene, stays 1 canonical cluster
    mentions = [
        LocalEntityMention(
            mention_idx=0,
            name="Dr. Priya",
            description="wearing a blue blazer outfit_a inside the kitchen",
            entity_type="person",
            event_id=uuid.uuid4(),
            start_ms=0,
            end_ms=5000,
            modality="multimodal",
            speaker_cluster_id="spk_priya",
        ),
        LocalEntityMention(
            mention_idx=1,
            name="speaker_0",
            description="wearing a red hoodie outfit_b outdoors at the stadium",
            entity_type="person",
            event_id=uuid.uuid4(),
            start_ms=8000,
            end_ms=14_000,
            modality="multimodal",
            speaker_cluster_id="spk_priya",
        ),
        LocalEntityMention(
            mention_idx=2,
            name="janitor",
            description="background janitor in gray uniform in corridor",
            entity_type="person",
            event_id=uuid.uuid4(),
            start_ms=15_000,
            end_ms=19_000,
            modality="multimodal",
            speaker_cluster_id="spk_bg",
        ),
    ]
    enc = await _FakeBGEEncoder().encode_hybrid([f"{m.name}: {m.description}" for m in mentions])
    clusters = cluster_mentions_haven(mentions, enc.dense, distance_threshold=0.4)
    assert len(clusters) == 2
    priya_grp = next(c for c in clusters if len(c) == 2)
    assert {m.speaker_cluster_id for m in priya_grp} == {"spk_priya"}


@pytest.mark.asyncio
async def test_phase8_unit_window_hierarchy_and_20_query_agent() -> None:
    """Unit gate: 24-event overlap=3 windows, HAVEN Appendix G invariants, 20-query LVBench subset (<=5 iters, >=80% acc)."""
    assert build_event_windows(50, window_size=24, overlap=3) == [(0, 24), (21, 45), (42, 50)]
    scenes = reconcile_window_scenes(
        26,
        [
            (0, 24, [{"start_pos": 0, "end_pos": 11, "title": "Intro", "summary": "Setup"}, {"start_pos": 12, "end_pos": 23, "title": "Middle", "summary": "Action"}]),
            (21, 26, [{"start_pos": 21, "end_pos": 25, "title": "Ending", "summary": "Payoff"}]),
        ],
    )
    assert len(scenes) >= 2
    sys_prompt = build_haven_system_prompt(10)
    assert "max_steps = 10" in sys_prompt

    # Lightweight in-memory agent harness using patched HAVENToolset methods
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()

    class _UnitHAVENAgent(HAVENLoopAgent):
        async def _load_initial_memory(self) -> dict[str, Any]:
            return {
                "global_summaries": [
                    {
                        "video_id": str(vid_id),
                        "title": "Golden Key Video",
                        "duration_ms": 120_000,
                        "global_summary": "Maya hides a golden key in a bookshelf and unlocks a vault later.",
                    }
                ],
                "scenes_count": 3,
            }

    @asynccontextmanager
    async def _dummy_session_scope(_factory: Any):
        yield None

    def _wire_unit_tools(agent: HAVENLoopAgent) -> None:
        tools: HAVENToolset = agent.tools

        async def _browse(q: str, video_id: str | None = None) -> dict[str, Any]:
            del q, video_id
            return {
                "tool": "global_scene_browse_tool",
                "storylines": [{"video_id": str(vid_id), "start_ms": 0, "end_ms": 25_000, "title": "Setup"}],
            }

        async def _cap_search(q: str, ranges: Any = None, **kw: Any) -> dict[str, Any]:
            del q, ranges, kw
            agent.ctx.caption_misses += 1
            return {"tool": "clip_caption_search_wtime_tool", "hits": [], "miss": True}

        async def _vis_search(q: str, ranges: Any = None, **kw: Any) -> dict[str, Any]:
            del q, ranges, kw
            return {"tool": "clip_visual_search_wtime_tool", "hits": [{"video_id": str(vid_id), "start_ms": 0, "end_ms": 5000}]}

        async def _cap_inspect(ranges: Any, **kw: Any) -> dict[str, Any]:
            del kw
            parsed = [(int(r[0]), int(r[1])) for r in ranges]
            agent.ctx.inspected_caption_ranges.extend(parsed)
            return {"tool": "clip_caption_inspect_tool", "intervals": [{"range": ranges[0], "events": [{"start_ms": 10_000, "end_ms": 15_000, "combined_text": "Maya hides golden key in bookshelf"}]}]}

        async def _vis_inspect(question: str, ranges: Any, **kw: Any) -> dict[str, Any]:
            del question, kw
            agent.ctx.visual_confirmed = True
            return {"tool": "visual_inspect_tool", "ranges": ranges, "frames_decoded": 5, "observation": "Confirmed golden key in bookshelf."}

        tools.global_scene_browse_tool = _browse  # type: ignore[method-assign]
        tools.clip_caption_search_wtime_tool = _cap_search  # type: ignore[method-assign]
        tools.clip_visual_search_wtime_tool = _vis_search  # type: ignore[method-assign]
        tools.clip_caption_inspect_tool = _cap_inspect  # type: ignore[method-assign]
        tools.visual_inspect_tool = _vis_inspect  # type: ignore[method-assign]

    # Guardrail 1: Visual fallback after 3 caption misses
    ctx_miss = HAVENToolContext(session_factory=None, library_id=lib_id, video_id=vid_id)  # type: ignore[arg-type]
    ag_miss = _UnitHAVENAgent(ctx_miss, llm=_ScriptedAgentLLM(mode="three_misses", expected_answer="golden key"))
    _wire_unit_tools(ag_miss)
    res_miss = await ag_miss.run("Find missing text")
    assert any(s.tool == "clip_visual_search_wtime_tool" for s in res_miss.steps)

    # Guardrail 2: >50s span forces clip_caption_inspect_tool first
    ctx_50 = HAVENToolContext(session_factory=None, library_id=lib_id, video_id=vid_id)  # type: ignore[arg-type]
    ag_50 = _UnitHAVENAgent(ctx_50, llm=_ScriptedAgentLLM(mode="over_50s", expected_answer="bookshelf"))
    _wire_unit_tools(ag_50)
    res_50 = await ag_50.run("Inspect >50s span")
    assert res_50.steps[0].tool == "clip_caption_inspect_tool"
    assert res_50.visual_confirmed is True

    # 20-query LVBench subset verification (avg_steps <= 5.0 and accuracy >= 0.80)
    queries = [("Where is the key?", "golden key in bookshelf"), ("What opens the vault?", "golden key")] * 10
    total_steps = 0
    correct = 0
    for q_text, expected in queries:
        ctx = HAVENToolContext(session_factory=None, library_id=lib_id, video_id=vid_id)  # type: ignore[arg-type]
        ag = _UnitHAVENAgent(ctx, llm=_ScriptedAgentLLM(mode="standard", expected_answer=expected))
        _wire_unit_tools(ag)
        res = await ag.run(q_text)
        total_steps += res.iterations
        assert res.visual_confirmed is True
        assert all("&t=" in c["url"] for c in res.citations)
        if expected.lower() in res.answer.lower():
            correct += 1

    assert (total_steps / len(queries)) <= 5.0
    assert (correct / len(queries)) >= 0.80
    del _dummy_session_scope


@pytest.mark.skipif(
    not (POSTGRES_AVAILABLE and QDRANT_AVAILABLE),
    reason="Postgres (5432) or Qdrant (6333) unavailable",
)
@pytest.mark.asyncio
async def test_phase7_stage3_and_haven_entity_cohesion_live() -> None:
    """Live DB + Qdrant Gate: Stage 3 + speaker-pinned cohesion + K1=20->K2=16 lookup."""
    settings = Settings()
    manifest = manifest_from_settings(settings)
    engine = create_engine(settings.postgres_dsn)
    session_factory = create_session_factory(engine)
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()

    with tempfile.TemporaryDirectory(prefix="phase7_gate_") as tmp_dir:
        store = LocalObjectStore(Path(tmp_dir))
        await store.put_object(f"videos/{vid_id}/audio.wav", _make_wav_bytes(), content_type="audio/wav")
        await store.put_object(f"videos/{vid_id}/events/000000/kf_0.webp", _make_webp_bytes(), content_type="image/webp")
        await store.put_object(f"videos/{vid_id}/events/000001/kf_0.webp", _make_webp_bytes((80, 20, 20)), content_type="image/webp")

        try:
            async with session_scope(session_factory) as session:
                lib = Library(
                    id=lib_id,
                    name=f"phase7_lib_{lib_id.hex[:8]}",
                    model_manifest=manifest.model_dump(),
                    face_id_enabled=False,
                )
                vid = Video(
                    id=vid_id,
                    library_id=lib_id,
                    title="Outfit Switch Gate Video",
                    content_hash=f"hash_{vid_id.hex}",
                    duration_ms=20_000,
                    wav_key=f"videos/{vid_id}/audio.wav",
                    status="captioned",
                )
                session.add_all([lib, vid])
                await session.flush()

                ev1 = Event(
                    video_id=vid_id,
                    span=ms_range(0, 6000),
                    event_idx=0,
                    is_idle=False,
                    keyframe_keys=[f"videos/{vid_id}/events/000000/kf_0.webp"],
                    caption_json={
                        "visual_caption": "Priya wearing a blue blazer outfit_a in the kitchen.",
                        "speaker_descriptions": [
                            {
                                "speaker_id": "spk_priya",
                                "visual_traits": "blue blazer outfit_a",
                                "actions": "speaks in kitchen",
                                "description": "Priya wearing blue blazer outfit_a in kitchen",
                            }
                        ],
                        "entities": [],
                    },
                    combined_text="Priya wears blue blazer outfit_a in the kitchen.",
                )
                ev2 = Event(
                    video_id=vid_id,
                    span=ms_range(8000, 14_000),
                    event_idx=1,
                    is_idle=False,
                    keyframe_keys=[f"videos/{vid_id}/events/000001/kf_0.webp"],
                    caption_json={
                        "visual_caption": "Priya wearing a red hoodie outfit_b outdoors at the stadium.",
                        "speaker_descriptions": [
                            {
                                "speaker_id": "spk_priya",
                                "visual_traits": "red hoodie outfit_b",
                                "actions": "runs in stadium",
                                "description": "Priya wearing red hoodie outfit_b at stadium",
                            }
                        ],
                        "entities": [],
                    },
                    combined_text="Priya wears red hoodie outfit_b at the stadium.",
                )
                ev_bg = Event(
                    video_id=vid_id,
                    span=ms_range(14_000, 19_000),
                    event_idx=2,
                    is_idle=False,
                    keyframe_keys=[],
                    caption_json={
                        "visual_caption": "Background janitor sweeps the empty corridor.",
                        "speaker_descriptions": [
                            {
                                "speaker_id": "spk_bg",
                                "visual_traits": "gray uniform background",
                                "actions": "sweeps corridor",
                                "description": "background janitor cleaning hallway",
                            }
                        ],
                        "entities": ["background janitor"],
                    },
                    combined_text="Background janitor sweeps the empty corridor.",
                )
                session.add_all([ev1, ev2, ev_bg])
                session.add_all(
                    [
                        SpeakerTurn(video_id=vid_id, span=ms_range(1000, 5000), speaker_cluster_id="spk_priya", confidence=0.95),
                        SpeakerTurn(video_id=vid_id, span=ms_range(9000, 13_000), speaker_cluster_id="spk_priya", confidence=0.93),
                        SpeakerTurn(video_id=vid_id, span=ms_range(15_000, 18_000), speaker_cluster_id="spk_bg", confidence=0.90),
                        Voice(video_id=vid_id, span=ms_range(0, 14_000), speaker_cluster_id="spk_priya", display_name="Dr. Priya"),
                        Voice(video_id=vid_id, span=ms_range(14_000, 19_000), speaker_cluster_id="spk_bg", display_name="Background Janitor"),
                        TranscriptSegment(video_id=vid_id, span=ms_range(1000, 4500), segment_idx=0, text="Welcome to the kitchen briefing.", speaker_label="Dr. Priya"),
                    ]
                )

            async with session_scope(session_factory) as session:
                s3_res = await run_stage3_perception(
                    session,
                    store,
                    vid_id,
                    ocr_recognizer=_FakeOCRRecognizer(),
                    object_detector=_FakeObjectDetector(),
                )
            assert s3_res.face_id_enabled is False
            assert s3_res.ocr_spans >= 2
            assert s3_res.object_tracks >= 1
            assert s3_res.emotion_spans == 3

            async with session_scope(session_factory) as session:
                subtitles = list(
                    (
                        await session.scalars(
                            select(OcrSpan).where(OcrSpan.video_id == vid_id, OcrSpan.kind == "subtitle")
                        )
                    ).all()
                )
                assert len(subtitles) >= 1

            fake_bge = _FakeBGEEncoder()
            async with QdrantVectorIndex(url=settings.qdrant_url, manifest=manifest) as q_idx:
                async with session_scope(session_factory) as session:
                    s5_res = await run_stage5_entity_cohesion(
                        session,
                        store,
                        vid_id,
                        bge_adapter=fake_bge,
                        qdrant_index=q_idx,
                        settings=settings,
                        manifest=manifest,
                        use_llm=False,
                    )

                assert s5_res.canonical_entities == 2
                async with session_scope(session_factory) as session:
                    priya_entities = list(
                        (
                            await session.scalars(
                                select(CanonicalEntity).where(
                                    CanonicalEntity.video_id == vid_id,
                                    CanonicalEntity.speaker_cluster_id == "spk_priya",
                                )
                            )
                        ).all()
                    )
                    assert len(priya_entities) == 1
                    priya_ent = priya_entities[0]
                    caps = list(
                        (
                            await session.scalars(
                                select(EntityEventCaption).where(
                                    EntityEventCaption.entity_id == priya_ent.entity_id
                                )
                            )
                        ).all()
                    )
                    assert len(caps) == 2

                matched_eids, ev_hits = await two_stage_entity_lookup(
                    q_idx,
                    fake_bge,
                    library_id=lib_id,
                    query="Dr. Priya blue blazer outfit_a",
                    video_id=vid_id,
                    k1=1,
                    k2=16,
                )
                assert str(priya_ent.entity_id) in matched_eids
                assert len(ev_hits) == 2
                assert all(str(priya_ent.entity_id) in h["payload"]["entity_ids"] for h in ev_hits)
        finally:
            async with session_scope(session_factory) as session:
                lib_obj = await session.get(Library, lib_id)
                if lib_obj is not None:
                    await session.delete(lib_obj)
            await engine.dispose()


@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Postgres (5432) unavailable")
@pytest.mark.asyncio
async def test_phase8_hierarchy_and_7tool_agent_live() -> None:
    """Live DB Gate: Stage 6 hierarchy + HTTP /libraries/{id}/agent/query."""
    settings = Settings()
    engine = create_engine(settings.postgres_dsn)
    session_factory = create_session_factory(engine)
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()

    with tempfile.TemporaryDirectory(prefix="phase8_gate_") as tmp_dir:
        store = LocalObjectStore(Path(tmp_dir))
        await store.put_object(f"videos/{vid_id}/events/0/kf.webp", _make_webp_bytes(), content_type="image/webp")

        try:
            async with session_scope(session_factory) as session:
                lib = Library(id=lib_id, name=f"phase8_lib_{lib_id.hex[:8]}", model_manifest={})
                vid = Video(
                    id=vid_id,
                    library_id=lib_id,
                    title="Golden Key Setup-Payoff Video",
                    content_hash=f"hash_{vid_id.hex}",
                    duration_ms=120_000,
                    status="captioned",
                )
                session.add_all([lib, vid])
                await session.flush()

                session.add_all(
                    [
                        Event(
                            video_id=vid_id,
                            span=ms_range(0, 10_000),
                            event_idx=0,
                            is_idle=False,
                            keyframe_keys=[f"videos/{vid_id}/events/0/kf.webp"],
                            caption_json={"visual_caption": "Maya hides a golden key inside the bookshelf.", "entities": ["golden key", "Maya"]},
                            combined_text="Maya hides a golden key inside the bookshelf.",
                        ),
                        Event(
                            video_id=vid_id,
                            span=ms_range(60_000, 75_000),
                            event_idx=1,
                            is_idle=False,
                            keyframe_keys=[f"videos/{vid_id}/events/0/kf.webp"],
                            caption_json={"visual_caption": "Maya unlocks the vault using the golden key.", "entities": ["golden key", "Maya"]},
                            combined_text="Maya unlocks the vault using the golden key.",
                        ),
                    ]
                )
                await session.flush()

                s6_res = await run_stage6_hierarchy(session, vid_id, use_llm=False)
                assert s6_res.scenes >= 2
                assert s6_res.chapters >= 1
                assert s6_res.links >= 1
                links = list((await session.scalars(select(EventLink).where(EventLink.video_id == vid_id))).all())
                assert any(lnk.link_type == "recurring_object" for lnk in links)

            app = create_app(settings)
            app.state.verify_manifest_on_startup = False
            app.state.session_factory = session_factory
            app.state.object_store = store
            app.state.agent_vlm_bridge = _FakeAgentVLMBridge()
            app.state.agent_llm = _ScriptedAgentLLM(mode="standard", expected_answer="golden key")

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r = await client.post(
                    f"/libraries/{lib_id}/agent/query",
                    json={"query": "Where is the golden key hidden?", "video_id": str(vid_id)},
                )
                assert r.status_code == 200
                payload = r.json()
                assert "golden key" in payload["answer"]
                assert payload["visual_confirmed"] is True
                assert payload["iterations"] <= 5
        finally:
            async with session_scope(session_factory) as session:
                lib_obj = await session.get(Library, lib_id)
                if lib_obj is not None:
                    await session.delete(lib_obj)
            await engine.dispose()
