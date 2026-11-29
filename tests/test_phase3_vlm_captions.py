from __future__ import annotations

import asyncio
import io
import json
import socket
import uuid
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from sqlalchemy import select

from apps.worker.adapters import (
    SpeakerDescription,
    VLLMVLMAdapter,
    VLMCaptionPayload,
)
from apps.worker.adapters.vllm import EVENT_CAPTION_RESPONSE_FORMAT
from apps.worker.scheduler import StageMajorScheduler
from apps.worker.stages._common import enqueue_stage4_vlm, save_npy_bytes
from apps.worker.stages.s4_vlm_captions import (
    build_combined_text,
    build_event_caption_prompt,
    format_speaker_descriptions_text,
    normalize_caption_payload,
    run_stage4_vlm_captions,
    should_reuse_neighbor_caption,
)
from eval.phase3_gate import (
    project_8hour_indexing_hours,
    verify_speaker_binding_invariants,
)
from packages.core.config import Settings
from packages.core.db.models import (
    ChunkState,
    Event,
    Library,
    ModelRun,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    ms_range,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.ports import Captioner
from packages.core.storage import LocalObjectStore


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)


def _make_webp_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80)
    return buf.getvalue()


@pytest.mark.asyncio
async def test_vllm_adapter_protocol_structured_payload_and_settings() -> None:
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:8001/v1/chat/completions"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "visual_caption": "Two hosts sit at a studio desk.",
                                    "speaker_descriptions": [
                                        {
                                            "speaker_id": "SPEAKER_00",
                                            "visual_traits": "person in navy blazer on the left",
                                            "actions": "speaking into desk microphone",
                                            "description": "SPEAKER_00 (person in navy blazer on the left) speaks into a microphone.",
                                        }
                                    ],
                                    "entities": ["SPEAKER_00", "microphone"],
                                    "actions": ["speaking"],
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            },
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = VLLMVLMAdapter(client=client)
        assert isinstance(adapter, Captioner)

        frame_webp = _make_webp_bytes((10, 40, 200))
        raw_out = await adapter.caption([frame_webp], "Describe speakers.")
        parsed = json.loads(raw_out)
        assert parsed["visual_caption"] == "Two hosts sit at a studio desk."
        assert parsed["speaker_descriptions"][0]["speaker_id"] == "SPEAKER_00"
        assert parsed["entities"] == ["SPEAKER_00", "microphone"]
        assert parsed["actions"] == ["speaking"]

    assert len(captured) == 1
    req_body = captured[0]
    assert req_body["model"] == "Qwen/Qwen3-VL-2B-Instruct"
    assert req_body["response_format"] == EVENT_CAPTION_RESPONSE_FORMAT
    user_parts = req_body["messages"][1]["content"]
    assert user_parts[0]["type"] == "image_url"
    assert user_parts[0]["image_url"]["url"].startswith("data:image/webp;base64,")
    assert user_parts[1] == {"type": "text", "text": "Describe speakers."}

    cfg_adapter = VLLMVLMAdapter.from_settings(Settings())
    assert cfg_adapter.completions_url == "http://localhost:8001/v1/chat/completions"
    assert cfg_adapter.model_name == "Qwen/Qwen3-VL-2B-Instruct"
    assert 8 <= cfg_adapter.max_concurrency <= 32
    await cfg_adapter.aclose()


@pytest.mark.asyncio
async def test_vllm_adapter_semaphore_concurrency_and_retry() -> None:
    in_flight = 0
    peak_in_flight = 0
    attempts_by_prompt: dict[str, int] = {}

    async def _async_handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            body = json.loads(request.content.decode("utf-8"))
            prompt_text = body["messages"][1]["content"][-1]["text"]
            count = attempts_by_prompt.get(prompt_text, 0) + 1
            attempts_by_prompt[prompt_text] = count
            await asyncio.sleep(0.02)

            if prompt_text == "event-0" and count == 1:
                return httpx.Response(503, json={"error": "overloaded"})

            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3-VL-2B-Instruct",
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "visual_caption": f"caption for {prompt_text}",
                                        "speaker_descriptions": [],
                                        "entities": [],
                                        "actions": [],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        finally:
            in_flight -= 1

    transport = httpx.MockTransport(_async_handler)
    frame = _make_webp_bytes((100, 100, 100))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = VLLMVLMAdapter(max_concurrency=8, max_retries=2, client=client)
        requests = [([frame], f"event-{i}") for i in range(24)]
        results = await adapter.caption_batch(requests)

    assert len(results) == 24
    assert peak_in_flight == 8
    assert attempts_by_prompt["event-0"] == 2
    assert results[0].payload.visual_caption == "caption for event-0"
    assert results[0].input_tokens == 10
    assert results[0].output_tokens == 5


def test_stage4_neighbor_reuse_and_speaker_binding_helpers() -> None:
    v_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_almost_a = np.array([0.99, 0.14, 0.0], dtype=np.float32)
    v_almost_a /= np.linalg.norm(v_almost_a)  # cosine ~ 0.9901 >= 0.97
    v_mid = np.array([0.94, 0.34, 0.0], dtype=np.float32)
    v_mid /= np.linalg.norm(v_mid)  # cosine ~ 0.9403 < 0.97

    assert should_reuse_neighbor_caption(
        v_a, ["SPEAKER_00", "SPEAKER_01"], v_almost_a, ["SPEAKER_01", "SPEAKER_00"]
    )
    assert not should_reuse_neighbor_caption(
        v_a, ["SPEAKER_00"], v_almost_a, ["SPEAKER_00", "SPEAKER_01"]
    )
    assert not should_reuse_neighbor_caption(
        v_a, ["SPEAKER_00"], v_mid, ["SPEAKER_00"]
    )
    assert not should_reuse_neighbor_caption(
        None, ["SPEAKER_00"], v_almost_a, ["SPEAKER_00"]
    )

    prompt = build_event_caption_prompt(
        start_ms=1000,
        end_ms=5500,
        speaker_turns=[(1200, 4800, "SPEAKER_00")],
        active_speaker_ids=["SPEAKER_00", "SPEAKER_01"],
        transcript_text="Hello everyone.",
    )
    assert "SPEAKER_00" in prompt
    assert "SPEAKER_01" in prompt
    assert "Hello everyone." in prompt

    # If VLM omits SPEAKER_01, normalize_caption_payload still binds every active speaker ID
    raw_payload = VLMCaptionPayload(
        visual_caption="Two presenters stand by a chart.",
        speaker_descriptions=[
            SpeakerDescription(
                speaker_id="SPEAKER_00",
                visual_traits="person in glasses holding a pointer",
                actions="pointing at chart",
                description="SPEAKER_00 (person in glasses holding a pointer) points at chart.",
            )
        ],
        entities=["chart"],
        actions=["pointing"],
    )
    normalized = normalize_caption_payload(
        raw_payload, ["SPEAKER_00", "SPEAKER_01"], transcript_text="Let us review."
    )
    ids = [sd.speaker_id for sd in normalized.speaker_descriptions]
    assert ids == ["SPEAKER_00", "SPEAKER_01"]
    assert all(sd.visual_traits.strip() for sd in normalized.speaker_descriptions)

    p_prime = format_speaker_descriptions_text(normalized.speaker_descriptions)
    combined = build_combined_text(p_prime, "Let us review.", normalized.visual_caption)
    # Verify [P'_i; T_i; V_i] order
    assert combined.splitlines() == [
        p_prime,
        "Let us review.",
        normalized.visual_caption,
    ]
    assert project_8hour_indexing_hours(3600_000, 900.0) == 2.0


@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="Live Postgres not reachable on localhost:5432")
@pytest.mark.asyncio
async def test_phase3_live_postgres_stage4_end_to_end(tmp_path: Path) -> None:
    engine = create_engine()
    factory = create_session_factory(engine)
    store = LocalObjectStore(tmp_path / "p3_store")
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()

    vlm_calls: list[str] = []

    async def _mock_vlm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt_text = body["messages"][1]["content"][-1]["text"]
        vlm_calls.append(prompt_text)

        # Parse active speaker IDs from prompt line "Active speaker IDs to bind: ..."
        active_spks: list[str] = []
        for line in prompt_text.splitlines():
            if line.startswith("Active speaker IDs to bind:"):
                raw_spks = line.split(":", 1)[1].strip()
                if raw_spks != "none":
                    active_spks = [s.strip() for s in raw_spks.split(",") if s.strip()]
                break

        spk_descs = [
            {
                "speaker_id": spk,
                "visual_traits": f"speaker {spk} wearing dark jacket on screen",
                "actions": "gesturing while talking",
                "description": f"{spk} (speaker {spk} wearing dark jacket on screen) is gesturing while talking.",
            }
            for spk in active_spks
        ]
        return httpx.Response(
            200,
            json={
                "model": "Qwen/Qwen3-VL-2B-Instruct",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "visual_caption": f"Active scene #{len(vlm_calls)} with speakers {','.join(active_spks)}.",
                                    "speaker_descriptions": spk_descs,
                                    "entities": active_spks + ["desk"],
                                    "actions": ["talking", "gesturing"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            },
        )

    try:
        # Prepare Stage 1a 1fps SigLIP vectors for 20s (1 vector per second)
        # [0..4s): idle; [4..8s): vec_A; [8..12s): vec_A' (cos >= 0.97);
        # [12..16s): vec_A' (cos >= 0.97, diff speaker); [16..20s): vec_B (cos < 0.97)
        vecs = np.zeros((20, 1152), dtype=np.float32)
        vecs[:4, 0] = 1.0
        vecs[4:8, 1] = 1.0
        vecs[8:16, 1] = 0.995
        vecs[8:16, 2] = 0.0998  # cos with vec_A ~ 0.995 >= 0.97
        vecs[16:20, 3] = 1.0  # orthogonal -> cos = 0.0 < 0.97
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs_fp16 = (vecs / norms).astype(np.float16)

        await store.put_object(
            f"videos/{vid_id}/chunks/0/frames_1fps.npy",
            save_npy_bytes(vecs_fp16),
            content_type="application/octet-stream",
        )
        await store.put_object(
            f"videos/{vid_id}/chunks/0/visual_signals.json",
            json.dumps(
                {
                    "timestamps_ms": [s * 1000 for s in range(20)],
                    "motion_energy": [0.0] * 4 + [0.2] * 16,
                    "ocr_boxes": [[] for _ in range(20)],
                }
            ).encode("utf-8"),
            content_type="application/json",
        )

        # Store WebP keyframes for active events 1..4
        kf_map: dict[int, list[str]] = {}
        for ev_idx in range(1, 5):
            keys: list[str] = []
            for kf_i in range(2):
                k = f"videos/{vid_id}/events/{ev_idx:06d}/kf_{kf_i}.webp"
                await store.put_object(
                    k, _make_webp_bytes((ev_idx * 40, kf_i * 60, 120)), content_type="image/webp"
                )
                keys.append(k)
            kf_map[ev_idx] = keys

        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"p3-lib-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    title="phase3-demo.mp4",
                    content_hash=f"p3-{vid_id}",
                    duration_ms=20_000,
                    status="segmented",
                )
            )
            await session.flush()

            session.add(
                ChunkState(
                    video_id=vid_id,
                    chunk_idx=0,
                    start_ms=0,
                    end_ms=20_000,
                    stage="s1a_visual",
                    status="done",
                )
            )
            session.add_all(
                [
                    Event(
                        video_id=vid_id,
                        span=ms_range(0, 4000),
                        event_idx=0,
                        is_idle=True,
                        keyframe_keys=[],
                    ),
                    Event(
                        video_id=vid_id,
                        span=ms_range(4000, 8000),
                        event_idx=1,
                        is_idle=False,
                        keyframe_keys=kf_map[1],
                    ),
                    Event(
                        video_id=vid_id,
                        span=ms_range(8000, 12000),
                        event_idx=2,
                        is_idle=False,
                        keyframe_keys=kf_map[2],
                    ),
                    Event(
                        video_id=vid_id,
                        span=ms_range(12000, 16000),
                        event_idx=3,
                        is_idle=False,
                        keyframe_keys=kf_map[3],
                    ),
                    Event(
                        video_id=vid_id,
                        span=ms_range(16000, 20000),
                        event_idx=4,
                        is_idle=False,
                        keyframe_keys=kf_map[4],
                    ),
                ]
            )
            session.add_all(
                [
                    SpeakerTurn(
                        video_id=vid_id,
                        span=ms_range(4200, 7800),
                        speaker_cluster_id="SPEAKER_00",
                    ),
                    SpeakerTurn(
                        video_id=vid_id,
                        span=ms_range(5000, 7900),
                        speaker_cluster_id="SPEAKER_01",
                    ),
                    # Event 2: identical speakers SPEAKER_00 & SPEAKER_01
                    SpeakerTurn(
                        video_id=vid_id,
                        span=ms_range(8100, 10000),
                        speaker_cluster_id="SPEAKER_00",
                    ),
                    SpeakerTurn(
                        video_id=vid_id,
                        span=ms_range(10100, 11800),
                        speaker_cluster_id="SPEAKER_01",
                    ),
                    # Event 3: only SPEAKER_00 -> speaker set changed!
                    SpeakerTurn(
                        video_id=vid_id,
                        span=ms_range(12200, 15500),
                        speaker_cluster_id="SPEAKER_00",
                    ),
                    # Event 4: only SPEAKER_00 -> cosine < 0.97!
                    SpeakerTurn(
                        video_id=vid_id,
                        span=ms_range(16200, 19500),
                        speaker_cluster_id="SPEAKER_00",
                    ),
                ]
            )
            session.add_all(
                [
                    TranscriptSegment(
                        video_id=vid_id,
                        span=ms_range(4200, 7800),
                        segment_idx=0,
                        text="Welcome to the briefing.",
                        speaker_label="SPEAKER_00",
                    ),
                    TranscriptSegment(
                        video_id=vid_id,
                        span=ms_range(8200, 11800),
                        segment_idx=1,
                        text="Here are today's metrics.",
                        speaker_label="SPEAKER_00",
                    ),
                    TranscriptSegment(
                        video_id=vid_id,
                        span=ms_range(12200, 15500),
                        segment_idx=2,
                        text="Switching to the engineering update.",
                        speaker_label="SPEAKER_00",
                    ),
                    TranscriptSegment(
                        video_id=vid_id,
                        span=ms_range(16200, 19500),
                        segment_idx=3,
                        text="And now the live demo.",
                        speaker_label="SPEAKER_00",
                    ),
                ]
            )
            await session.flush()
            enqueued = await enqueue_stage4_vlm(session, vid_id)
            assert enqueued is True

        transport = httpx.MockTransport(_mock_vlm_handler)
        async with httpx.AsyncClient(transport=transport) as http_client:
            adapter = VLLMVLMAdapter(max_concurrency=16, client=http_client)
            handlers = StageMajorScheduler(
                session_factory=factory,
                object_store=store,
                reclaim_stale_seconds=None,
            ).handlers
            # Inject mock HTTP adapter for s4_vlm handler while exercising scheduler flow
            handlers["s4_vlm"].load_model = lambda: adapter
            handlers["s4_vlm"].unload_model = lambda _m: None

            scheduler = StageMajorScheduler(
                session_factory=factory,
                object_store=store,
                handlers=handlers,
                reclaim_stale_seconds=None,
            )
            stats = await scheduler.run_once()
            assert stats.processed["s4_vlm"] == 1

        assert len(vlm_calls) == 3  # Events 1, 3, 4; Event 0 skipped, Event 2 reused!

        async with session_scope(factory) as session:
            db_events = list(
                (
                    await session.scalars(
                        select(Event).where(Event.video_id == vid_id).order_by(Event.event_idx.asc())
                    )
                ).all()
            )
            assert len(db_events) == 5

            # Event 0 (idle) skipped
            assert db_events[0].is_idle is True
            assert db_events[0].caption_json == {}
            assert db_events[0].combined_text == ""

            # Event 2 reused Event 1's visual_caption + speaker_descriptions, with its OWN T_2
            assert db_events[2].caption_json == db_events[1].caption_json
            assert "Here are today's metrics." in db_events[2].combined_text
            assert "Welcome to the briefing." not in db_events[2].combined_text
            assert "SPEAKER_00" in db_events[2].combined_text
            assert "SPEAKER_01" in db_events[2].combined_text

            # Verify speaker binding invariants across all events
            expected_spks = {
                db_events[1].id: ["SPEAKER_00", "SPEAKER_01"],
                db_events[2].id: ["SPEAKER_00", "SPEAKER_01"],
                db_events[3].id: ["SPEAKER_00"],
                db_events[4].id: ["SPEAKER_00"],
            }
            inv = verify_speaker_binding_invariants(db_events, expected_spks)
            assert inv["passed"] is True, inv

            vid_row = await session.get(Video, vid_id)
            assert vid_row is not None and vid_row.status == "captioned"

            run_row = await session.scalar(
                select(ModelRun).where(ModelRun.video_id == vid_id, ModelRun.stage == "s4_vlm")
            )
            assert run_row is not None
            assert run_row.metrics["vlm_calls"] == 3
            assert run_row.metrics["reused_captions"] == 1
            assert run_row.metrics["idle_events"] == 1

            # Also verify direct call to run_stage4_vlm_captions on empty-event video
            empty_vid_id = uuid.uuid4()
            session.add(
                Video(
                    id=empty_vid_id,
                    library_id=lib_id,
                    content_hash=f"empty-{empty_vid_id}",
                    duration_ms=0,
                )
            )
            await session.flush()
            async with httpx.AsyncClient(transport=transport) as http_client:
                res_empty = await run_stage4_vlm_captions(
                    session,
                    store,
                    empty_vid_id,
                    vlm_adapter=VLLMVLMAdapter(client=http_client),
                )
                assert res_empty.total_events == 0
                assert res_empty.vlm_calls == 0
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()
