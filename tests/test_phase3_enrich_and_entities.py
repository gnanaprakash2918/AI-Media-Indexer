from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import httpx
import pytest
from PIL import Image

from apps.api.main import create_app
from apps.worker.adapters import (
    DeterministicHashEmbedder,
    DiarizedSpan,
    OCRLine,
    TrackedObservation,
    VLMEventAnalysis,
    VLLMGemmaClient,
    cluster_track_embeddings,
    link_speakers_to_entities,
    match_speaker_for_span,
    parse_burned_in_clock,
)
from apps.worker.adapters.vllm_client import resolve_chat_completions_url
from apps.worker.stages.s2_enrich import run_s2_enrich
from eval.fixtures.make_timecode_video import build_vfr_timecode_video
from packages.core.config import Settings
from packages.core.db import (
    Chunk,
    Event,
    MediaAsset,
    StageRun,
    TranscriptSegment,
    Video,
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.domain import NormBox
from packages.core.storage import LocalObjectStore
from packages.core.vector import QdrantVectorIndex


def test_vllm_url_resolution_and_clock_ocr() -> None:
    assert resolve_chat_completions_url("http://localhost:8001/v1") == "http://localhost:8001/v1/chat/completions"
    assert resolve_chat_completions_url("http://gpu-box:9000") == "http://gpu-box:9000/v1/chat/completions"
    assert parse_burned_in_clock("CAM-04 2026-12-17 14:22:09 EXIT") == "2026-12-17 14:22:09"


@pytest.mark.asyncio
async def test_gemma4_vllm_structured_analysis() -> None:
    payload = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "caption": "A person in a red jacket opens the exit door.",
                            "actions": ["opening door"],
                            "objects": ["door", "red jacket"],
                            "entities": ["Dr. Rao"],
                            "shot_type": "medium",
                            "cinematography": "eye-level static",
                            "moderation_flags": [],
                            "uncertainty": None,
                        }
                    )
                }
            }
        ]
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    async with httpx.AsyncClient(transport=transport) as http:
        client = VLLMGemmaClient(
            base_url="http://custom-gemma-endpoint:8001/v1",
            model="google/gemma-4-12b",
            client=http,
        )
        res = await client.analyze_event(
            frames=[Image.new("RGB", (64, 64), (200, 30, 30))],
            transcript="give it back",
            ocr_text="EXIT",
        )
    assert res.caption.startswith("A person in a red jacket")
    assert "EXIT" or "door" in res.objects
    assert res.entities == ["Dr. Rao"]


def test_tracking_clustering_and_active_speaker_linking() -> None:
    clusters = cluster_track_embeddings(
        {
            "trk_1": [1.0, 0.0, 0.0],
            "trk_2": [0.98, 0.1, 0.0],
            "trk_3": [0.0, 1.0, 0.0],
        },
        cosine_threshold=0.8,
    )
    assert clusters["trk_1"] == clusters["trk_2"]
    assert clusters["trk_1"] != clusters["trk_3"]

    turns = [DiarizedSpan(speaker_id="SPEAKER_00", start_ms=1000, end_ms=3000)]
    assert match_speaker_for_span(1200, 2500, turns) == "SPEAKER_00"
    ent_a = uuid.uuid4()
    obs = [
        TrackedObservation(
            track_id="trk_1",
            frame_ms=1500,
            label="person",
            box=NormBox(x1=0.1, y1=0.1, x2=0.4, y2=0.8),
        ),
        TrackedObservation(
            track_id="trk_1",
            frame_ms=2000,
            label="person",
            box=NormBox(x1=0.1, y1=0.1, x2=0.4, y2=0.8),
        ),
    ]
    linked = link_speakers_to_entities(turns, obs, {"trk_1": ent_a})
    assert linked["SPEAKER_00"] == ent_a


class _FakeVLM:
    async def analyze_event(self, *, frames, transcript="", ocr_text="") -> VLMEventAnalysis:
        return VLMEventAnalysis(
            caption="Person walking past EXIT sign.",
            actions=["walking"],
            objects=["sign"],
            entities=["Alice"],
            shot_type="wide",
        )

    async def refine_transcript(self, *, raw_text, visual_context="", ocr_text="", language="en") -> str:
        return raw_text


class _FakeTracker:
    async def track_frames(self, frames, frame_pts_ms, *, classes=None):
        return [
            TrackedObservation(
                track_id="trk_1",
                frame_ms=int(frame_pts_ms[0]) if frame_pts_ms else 500,
                label="person",
                box=NormBox(x1=0.2, y1=0.2, x2=0.5, y2=0.9),
                confidence=0.95,
                face_embedding=[1.0, 0.0, 0.0],
            )
        ]


class _FakeDiarizer:
    async def diarize_chunk(self, audio_path, *, offset_ms=0, start_s=0.0, duration_s=None):
        return [DiarizedSpan(speaker_id="SPEAKER_00", start_ms=offset_ms, end_ms=offset_ms + 3000)]


class _FakeOCR:
    async def extract_lines(self, image):
        return [OCRLine(text="EXIT 00:00:01.000", confidence=0.99)]


@pytest.mark.asyncio
async def test_phase3_s2_enrich_naming_red_boxes_and_diarization(tmp_path: Path) -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with Postgres + Qdrant running")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    settings = Settings(
        object_store_path=tmp_path / "objects",
        qdrant_collection=f"test_p3_{uuid.uuid4().hex[:8]}",
    )
    store = LocalObjectStore(settings.object_store_path)
    src = tmp_path / "sample.mp4"
    build_vfr_timecode_video(src, duration_s=3.0)

    vid = uuid.uuid4()
    chunk_id = uuid.uuid4()
    ev_id = uuid.uuid4()
    import io
    import wave

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 48000)

    await store.put_file(f"videos/{vid}/proxy.mp4", src)
    await store.put_bytes(f"videos/{vid}/audio_16k.wav", wav_buf.getvalue())
    buf_img = Image.new("RGB", (128, 72), (180, 40, 40))

    b = io.BytesIO()
    buf_img.save(b, format="WEBP")
    await store.put_bytes(f"videos/{vid}/keyframes/{ev_id}.webp", b.getvalue())

    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    app = create_app(settings=settings, session_factory=factory, object_store=store)

    try:
        async with session_scope(factory) as session:
            session.add(
                Video(
                    id=vid,
                    title="phase3-test",
                    content_hash=f"hash-{vid}",
                    duration_ms=3000,
                    has_video=True,
                    has_audio=True,
                    status="searchable",
                )
            )
            await session.flush()
            session.add(MediaAsset(video_id=vid, asset_type="proxy", object_key=f"videos/{vid}/proxy.mp4"))
            session.add(MediaAsset(video_id=vid, asset_type="audio_16k", object_key=f"videos/{vid}/audio_16k.wav"))
            session.add(
                Chunk(
                    id=chunk_id,
                    video_id=vid,
                    chunk_index=0,
                    start_ms=0,
                    end_ms=3000,
                    overlap_start_ms=0,
                    overlap_end_ms=3000,
                )
            )
            await session.flush()
            session.add(
                Event(
                    id=ev_id,
                    video_id=vid,
                    chunk_id=chunk_id,
                    start_ms=0,
                    end_ms=3000,
                    best_frame_ms=1000,
                    transcript_text="hello world",
                )
            )
            session.add(
                TranscriptSegment(
                    video_id=vid,
                    start_ms=200,
                    end_ms=2000,
                    text="hello world",
                )
            )
            run = StageRun(video_id=vid, chunk_id=chunk_id, stage="s2_enrich", status="leased")
            session.add(run)
            await session.flush()

            res = await run_s2_enrich(
                session,
                store,
                settings,
                run,
                vlm_client=_FakeVLM(),
                embedder=DeterministicHashEmbedder(dim=768),
                tracker=_FakeTracker(),
                diarizer=_FakeDiarizer(),
                ocr=_FakeOCR(),
                vector_index=qdrant,
            )
            assert res["events_enriched"] == 1
            assert res["track_observations"] == 1
            assert res["speaker_turns"] == 1

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_ents = await client.get(f"/videos/{vid}/entities")
            assert r_ents.status_code == 200
            ents = r_ents.json()
            assert len(ents) == 1
            ent_id = ents[0]["id"]

            r_name = await client.post(
                f"/entities/{ent_id}/name",
                json={"name": "Alice", "color": "#ef4444"},
            )
            assert r_name.status_code == 200
            assert r_name.json()["name"] == "Alice"
            assert r_name.json()["is_named"] is True

            r_ov = await client.get(f"/videos/{vid}/overlays", params={"entity_name": "Alice"})
            assert r_ov.status_code == 200
            overlays = r_ov.json()["overlays"]
            assert len(overlays) == 1
            assert overlays[0]["color"] == "#ef4444"
            assert overlays[0]["name"] == "Alice"

            r_spk = await client.get(f"/videos/{vid}/speakers")
            assert r_spk.status_code == 200
            assert r_spk.json()["transcript"][0]["speaker_name"] == "Alice"

            r_srt = await client.get(f"/media/{vid}/subtitles.srt")
            assert r_srt.status_code == 200
            assert "[Alice] hello world" in r_srt.text
    finally:
        try:
            await qdrant._client.delete_collection(settings.qdrant_collection)
        except Exception:
            pass
        await qdrant.close()
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(Video).where(Video.id == vid))
        await engine.dispose()
