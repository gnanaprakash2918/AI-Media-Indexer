from __future__ import annotations

import io
import json
import socket
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image
from qdrant_client import models

from apps.api.main import create_app
from apps.api.retrieval import (
    BGERerankerAdapter,
    KnownEntityEntry,
    ModalityCandidate,
    QueryPlanner,
    RuleRouter,
    VLMVerifier,
    execute_rule_sql,
    fuse_candidates,
    rerank_candidates,
    snap_bounds,
)
from apps.worker.adapters.bge_m3 import BGEM3EncodedBatch, SparseVectorData
from packages.core.config import Settings
from packages.core.db.models import (
    Appearance,
    CanonicalEntity,
    ChunkState,
    EntityEventCaption,
    Event,
    Library,
    OcrSpan,
    Shot,
    TranscriptSegment,
    Video,
    Word,
    ms_range,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.domain import QueryPlan
from packages.core.ports import Reranker
from packages.core.storage import LocalObjectStore
from packages.core.vector import QdrantVectorIndex, deterministic_point_id


def _tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


POSTGRES_AVAILABLE = _tcp_open("127.0.0.1", 5432)
QDRANT_AVAILABLE = _tcp_open("127.0.0.1", 6333)


def _make_webp(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (48, 48), color=color)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80)
    return buf.getvalue()


def test_rule_router_sub5ms_and_route_classification() -> None:
    alice_id = uuid.uuid4()
    router = RuleRouter(
        [KnownEntityEntry(entity_id=alice_id, name="Alice Chen", aliases=("Alice",))]
    )

    t0 = time.perf_counter()
    r_quote = router.route('where did they say "quantum battery"')
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 5.0
    assert r_quote.route_kind == "exact_quote"
    assert r_quote.quoted_phrases == ("quantum battery",)
    assert r_quote.bypass_llm_planner is True

    r_ent = router.route("show scenes with Alice")
    assert r_ent.route_kind == "entity_lookup"
    assert len(r_ent.matched_entities) == 1
    assert r_ent.matched_entities[0].entity_id == alice_id

    r_cnt = router.route("how many times does Alice appear?")
    assert r_cnt.route_kind == "aggregate_count"
    assert r_cnt.sql_template == "count_matching_spans"

    r_dur = router.route("how long does Alice speak?")
    assert r_dur.route_kind == "duration_query"
    assert r_dur.sql_template == "sum_matching_span_duration"

    r_first = router.route("when did Alice first appear?")
    assert r_first.route_kind == "temporal_extremum"
    assert r_first.extremum == "first"

    r_last = router.route('last time "quantum battery" was mentioned')
    assert r_last.route_kind == "temporal_extremum"
    assert r_last.extremum == "last"

    r_hyb = router.route("person walking into a brightly lit laboratory")
    assert r_hyb.route_kind == "hybrid"
    assert r_hyb.bypass_llm_planner is False


@pytest.mark.asyncio
async def test_query_planner_tamil_translation_timeout_and_cache() -> None:
    calls = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        if "slow_timeout_query" in user_msg:
            import asyncio

            await asyncio.sleep(0.25)

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "visual": "person wearing a red shirt",
                                    "visual_en": "person wearing a red shirt",
                                    "speech": "சிவப்பு சட்டை",
                                    "ocr": "",
                                    "audio": "speech",
                                    "entities": ["Speaker"],
                                    "anchor": "",
                                    "relation": "",
                                    "level": "event",
                                }
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        planner = QueryPlanner(timeout_s=0.08, cache_size=64, client=client)

        # Tamil query -> visual_en translated to English for SigLIP, raw_query kept for BGE-M3
        res1 = await planner.plan("சிவப்பு சட்டை அணிந்த நபர்", scope_key="lib1")
        assert res1.cache_hit is False
        assert res1.timed_out is False
        assert res1.siglip_query_en == "person wearing a red shirt"
        assert res1.bge_query_multilingual == "சிவப்பு சட்டை அணிந்த நபர்"
        assert res1.plan.speech == "சிவப்பு சட்டை"
        assert res1.plan.level == "event"

        # Repeated query hits LRU cache -> 0 extra LLM calls
        res2 = await planner.plan("சிவப்பு சட்டை அணிந்த நபர்", scope_key="lib1")
        assert res2.cache_hit is True
        assert calls == 1

        # Timeout triggers clean heuristic fallback within timeout budget
        res_to = await planner.plan("slow_timeout_query", scope_key="lib1")
        assert res_to.timed_out is True
        assert res_to.used_fallback is True
        assert res_to.plan.raw_query == "slow_timeout_query"


def test_temporal_fusion_gaussian_renormalization_and_bound_snapper() -> None:
    lib_id = uuid.uuid4()
    silent_vid = uuid.uuid4()
    av_vid = uuid.uuid4()
    av_ev_id = uuid.uuid4()
    plan = QueryPlan(
        raw_query="person holding microphone",
        modalities=("vision", "audio"),
        visual="person holding microphone",
        visual_en="person holding microphone",
        speech="",
        audio="speech",
    )

    cands = [
        ModalityCandidate(
            video_id=silent_vid,
            library_id=lib_id,
            event_id=uuid.uuid4(),
            start_ms=10_000,
            end_ms=15_000,
            modality="vision",
            channel="qdrant",
            score=0.90,
        ),
        ModalityCandidate(
            video_id=av_vid,
            library_id=lib_id,
            event_id=av_ev_id,
            start_ms=20_000,
            end_ms=25_000,
            modality="vision",
            channel="qdrant",
            score=0.90,
        ),
        # Audio hit 2 seconds away from av_vid window (Gaussian decay boosts av_vid)
        ModalityCandidate(
            video_id=av_vid,
            library_id=lib_id,
            event_id=None,
            start_ms=27_000,
            end_ms=29_000,
            modality="audio",
            channel="clap",
            score=0.80,
        ),
    ]
    flags = {
        silent_vid: {"has_video": True, "has_audio": False},
        av_vid: {"has_video": True, "has_audio": True},
    }
    fused = fuse_candidates(cands, plan, video_modality_flags=flags)
    assert len(fused) == 3

    silent_hit = next(f for f in fused if f.video_id == silent_vid)
    av_hit = next(f for f in fused if f.event_id == av_ev_id)
    assert silent_hit.unchecked_constraints == ("audio",)
    assert av_hit.unchecked_constraints == ()
    # On silent video, vision lambda renormalized to 1.0 -> score == 0.90
    assert silent_hit.score == pytest.approx(0.90, abs=1e-4)
    # On AV video, audio hit decayed by exp(-2000^2 / (2 * 10000^2)) ~ 0.9802 boosts score
    assert av_hit.modality_scores["audio"] == pytest.approx(0.80 * 0.980199, abs=1e-3)

    # Bound snapper: snap to SigLIP contiguous run, matching words, and nearby shot cuts
    unit_vecs = np.zeros((10, 4), dtype=np.float32)
    unit_vecs[:2, 1] = 1.0  # different shot
    unit_vecs[2:7, 0] = 1.0  # 2000..6999 contiguous run
    unit_vecs[7:, 2] = 1.0  # different shot
    snapped_s, snapped_e = snap_bounds(
        3000,
        5000,
        duration_ms=10_000,
        shot_cuts_ms=[1900, 7100],
        word_spans_ms=[(2900, 3400, "hello")],
        query_tokens={"hello"},
        siglip_ts_ms=[i * 1000 for i in range(10)],
        siglip_unit_vecs=unit_vecs,
    )
    assert snapped_s == 1900
    assert snapped_e == 7100


@pytest.mark.asyncio
async def test_reranker_and_cached_vlm_verifier_refusal() -> None:
    torch = pytest.importorskip("torch")

    class FakeTok:
        def __call__(self, pairs: list[list[str]], **_kw: Any) -> dict[str, Any]:
            ids = torch.ones((len(pairs), 4), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": ids}

    class FakeCE:
        def __call__(self, input_ids: Any, attention_mask: Any) -> Any:
            del attention_mask
            n = input_ids.shape[0]
            logits = torch.tensor([[-2.0] if i == 0 else [3.0] for i in range(n)])
            return SimpleNamespace(logits=logits)

    reranker = BGERerankerAdapter(tokenizer=FakeTok(), model=FakeCE(), device="cpu")
    assert isinstance(reranker, Reranker)

    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    ev_a = uuid.uuid4()
    ev_b = uuid.uuid4()
    cands = [
        fuse_candidates(
            [
                ModalityCandidate(
                    video_id=vid_id,
                    library_id=lib_id,
                    event_id=ev_a,
                    start_ms=0,
                    end_ms=3000,
                    modality="text",
                    channel="qdrant",
                    score=0.95,
                    snippet="unrelated",
                )
            ],
            QueryPlan(raw_query="target"),
        )[0],
        fuse_candidates(
            [
                ModalityCandidate(
                    video_id=vid_id,
                    library_id=lib_id,
                    event_id=ev_b,
                    start_ms=4000,
                    end_ms=7000,
                    modality="text",
                    channel="qdrant",
                    score=0.50,
                    snippet="exact match",
                )
            ],
            QueryPlan(raw_query="target"),
        )[0],
    ]
    reranked = await rerank_candidates("target", cands, reranker)
    assert reranked[0].event_id == ev_b

    # Cached VLM verifier & explicit not_found refusal
    vlm_calls = 0

    def _vlm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        vlm_calls += 1
        body = json.loads(request.content.decode("utf-8"))
        user_txt = body["messages"][1]["content"][-1]["text"]
        if "impossible_query" in user_txt:
            verdict = "not_found"
            conf = 0.95
        else:
            verdict = "verified"
            conf = 0.92
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": verdict,
                                    "confidence": conf,
                                    "reason": f"checked ({verdict})",
                                    "refined_start_ms": 4200,
                                    "refined_end_ms": 6800,
                                }
                            )
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_vlm_handler)) as client:
        verifier = VLMVerifier(client=client)
        res1 = await verifier.verify_candidates("target", reranked[:1])
        assert res1.status == "verified"
        assert res1.hits[0].candidate.start_ms == 4200
        assert res1.hits[0].cache_hit is False
        assert vlm_calls == 1

        # Second call with same (query_hash, event_id) hits cache -> 0 new VLM calls
        res2 = await verifier.verify_candidates("  Target ", reranked[:1])
        assert res2.hits[0].cache_hit is True
        assert vlm_calls == 1

        # Explicit not_found refusal
        res_refused = await verifier.verify_candidates("impossible_query", reranked[:1])
        assert res_refused.status == "not_found"
        assert res_refused.refusal_reason is not None


@pytest.mark.skipif(
    not (POSTGRES_AVAILABLE and QDRANT_AVAILABLE),
    reason="Live Postgres (5432) and Qdrant (6333) required",
)
@pytest.mark.asyncio
async def test_phase5_live_postgres_qdrant_sse_stream_and_sql_templates(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    engine = create_engine()
    factory = create_session_factory(engine)
    store = LocalObjectStore(tmp_path / "p5_store")
    q_index = QdrantVectorIndex()

    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    ent_id = uuid.uuid4()
    ev1_id = uuid.uuid4()
    ev2_id = uuid.uuid4()

    class FakeBGE:
        async def encode_hybrid(self, texts: list[str]) -> BGEM3EncodedBatch:
            rows = []
            sps = []
            for t in texts:
                v = np.zeros((1024,), dtype=np.float32)
                if "solar" in t.lower() or "சூரிய" in t:
                    v[0] = 1.0
                    sps.append(SparseVectorData(indices=[101], values=[1.5]))
                else:
                    v[1] = 1.0
                    sps.append(SparseVectorData(indices=[202], values=[1.0]))
                rows.append(v)
            return BGEM3EncodedBatch(dense=np.stack(rows, axis=0), sparse=sps)

    class FakeSigLIPText:
        async def encode_text(self, texts: list[str]) -> list[list[float]]:
            v = [0.0] * 1152
            if "panel" in texts[0].lower() or "solar" in texts[0].lower():
                v[0] = 1.0
            else:
                v[2] = 1.0
            return [v]

    class FakeTok:
        def __call__(self, pairs: list[list[str]], **_kw: Any) -> dict[str, Any]:
            ids = torch.ones((len(pairs), 4), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": ids}

    class FakeCE:
        def __call__(self, input_ids: Any, attention_mask: Any) -> Any:
            del attention_mask
            n = input_ids.shape[0]
            return SimpleNamespace(logits=torch.full((n, 1), 2.5))

    def _vlm_verify_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "verified",
                                    "confidence": 0.96,
                                    "reason": "Solar panel visible in keyframes",
                                    "refined_start_ms": 2000,
                                    "refined_end_ms": 6000,
                                }
                            )
                        }
                    }
                ]
            },
        )

    try:
        await q_index.ensure_all_collections()
        kf_key = f"videos/{vid_id}/events/000000/kf_0.webp"
        await store.put_object(kf_key, _make_webp((20, 120, 220)), content_type="image/webp")

        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"p5-lib-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    title="solar-briefing.mp4",
                    content_hash=f"p5-{vid_id}",
                    duration_ms=20_000,
                    modality_flags={"has_video": True, "has_audio": True},
                    status="indexed",
                )
            )
            await session.flush()
            session.add(
                ChunkState(video_id=vid_id, chunk_idx=0, stage="s1a_visual", status="done")
            )
            session.add_all(
                [
                    Shot(video_id=vid_id, span=ms_range(2000, 6200), shot_idx=0),
                    Shot(video_id=vid_id, span=ms_range(10000, 15000), shot_idx=1),
                    CanonicalEntity(
                        entity_id=ent_id,
                        library_id=lib_id,
                        video_id=vid_id,
                        name="Dr. Priya",
                        aliases=["Priya"],
                        summary="Solar engineer",
                    ),
                    Event(
                        id=ev1_id,
                        video_id=vid_id,
                        span=ms_range(2100, 6100),
                        event_idx=0,
                        is_idle=False,
                        keyframe_keys=[kf_key],
                        combined_text="Dr. Priya explains solar panel efficiency",
                    ),
                    Event(
                        id=ev2_id,
                        video_id=vid_id,
                        span=ms_range(10000, 14500),
                        event_idx=1,
                        is_idle=False,
                        keyframe_keys=[kf_key],
                        combined_text="Dr. Priya closes the workshop",
                    ),
                ]
            )
            await session.flush()
            session.add_all(
                [
                    Appearance(
                        entity_id=ent_id,
                        video_id=vid_id,
                        event_id=ev1_id,
                        span=ms_range(2100, 6100),
                        confidence=0.95,
                    ),
                    Appearance(
                        entity_id=ent_id,
                        video_id=vid_id,
                        event_id=ev2_id,
                        span=ms_range(10000, 14500),
                        confidence=0.92,
                    ),
                    EntityEventCaption(
                        entity_id=ent_id,
                        event_id=ev1_id,
                        video_id=vid_id,
                        focused_caption="Dr. Priya points to a solar panel diagram",
                    ),
                    TranscriptSegment(
                        video_id=vid_id,
                        span=ms_range(2200, 5800),
                        segment_idx=0,
                        text="This solar panel reaches high efficiency.",
                    ),
                    Word(
                        video_id=vid_id,
                        span=ms_range(2300, 2900),
                        word_idx=0,
                        text="solar",
                        normalized_text="solar",
                    ),
                    OcrSpan(
                        video_id=vid_id,
                        span=ms_range(2500, 5500),
                        text="SOLAR PANEL 24%",
                    ),
                ]
            )
            await session.flush()

        # Upsert Qdrant segments + entities_events points
        v_solar = [0.0] * 1024
        v_solar[0] = 1.0
        sig_solar = [0.0] * 1152
        sig_solar[0] = 1.0
        await q_index.upsert(
            "segments",
            [
                {
                    "id": deterministic_point_id("event", ev1_id),
                    "vector": {
                        "bge_m3": v_solar,
                        "bge_m3_sparse": {"indices": [101], "values": [1.5]},
                        "siglip": sig_solar,
                    },
                    "payload": {
                        "library_id": str(lib_id),
                        "video_id": str(vid_id),
                        "level": "event",
                        "start_ms": 2100,
                        "end_ms": 6100,
                        "entity_ids": [str(ent_id)],
                        "tags": ["vision"],
                    },
                }
            ],
        )

        # Verify parameterized SQL rule templates directly against live Postgres
        async with session_scope(factory) as session:
            rr = RuleRouter([KnownEntityEntry(entity_id=ent_id, name="Dr. Priya", aliases=("Priya",))])
            cnt_res = await execute_rule_sql(
                session, rr.route("how many times does Priya appear?"), lib_id
            )
            assert cnt_res is not None and cnt_res.count == 2
            assert cnt_res.total_duration_ms == 8500

            first_res = await execute_rule_sql(
                session, rr.route("when did Priya first appear?"), lib_id
            )
            assert first_res is not None and first_res.hits[0]["start_ms"] == 2100

            last_res = await execute_rule_sql(
                session, rr.route("when did Priya last appear?"), lib_id
            )
            assert last_res is not None and last_res.hits[0]["start_ms"] == 10000

        # Verify 3 progressive SSE events via FastAPI /libraries/{id}/search/stream
        async with httpx.AsyncClient(transport=httpx.MockTransport(_vlm_verify_handler)) as vlm_http:
            app = create_app(Settings(storage_backend="local", local_storage_path=tmp_path))
            app.state.verify_manifest_on_startup = False
            app.state.engine = engine
            app.state.session_factory = factory
            app.state.object_store = store
            app.state.qdrant_index = q_index
            app.state.bge_encoder = FakeBGE()
            app.state.siglip_text_encoder = FakeSigLIPText()
            app.state.reranker = BGERerankerAdapter(
                tokenizer=FakeTok(), model=FakeCE(), device="cpu"
            )
            app.state.vlm_verifier = VLMVerifier(client=vlm_http)
            app.state.enable_vlm_verifier = True

            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.get(
                    f"/libraries/{lib_id}/search/stream",
                    params={"q": "Dr. Priya solar panel", "limit": 5},
                )
                assert resp.status_code == 200
                assert resp.headers["content-type"].startswith("text/event-stream")

                events_parsed: list[tuple[str, dict[str, Any]]] = []
                for block in resp.text.strip().split("\n\n"):
                    ev_name = ""
                    ev_data = ""
                    for line in block.splitlines():
                        if line.startswith("event:"):
                            ev_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            ev_data = line.split(":", 1)[1].strip()
                    if ev_name and ev_data:
                        events_parsed.append((ev_name, json.loads(ev_data)))

                assert [name for name, _ in events_parsed] == [
                    "page_1",
                    "reranked",
                    "verified",
                ]
                p1_data = events_parsed[0][1]
                assert p1_data["elapsed_ms"] < 505.0
                assert len(p1_data["hits"]) >= 1
                assert p1_data["hits"][0]["span"]["start_ms"] == 2000

                rr_data = events_parsed[1][1]
                assert rr_data["reranker_used"] is True
                assert "reranker" in rr_data["hits"][0]["metadata"]["modality_scores"]

                ver_data = events_parsed[2][1]
                assert ver_data["status"] == "verified"
                assert ver_data["hits"][0]["metadata"]["verification_badge"] == "verified"
                assert ver_data["hits"][0]["span"] == {"start_ms": 2000, "end_ms": 6000}
    finally:
        lib_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="library_id", match=models.MatchValue(value=str(lib_id))
                )
            ]
        )
        if await q_index.client.collection_exists("segments"):
            await q_index.client.delete(
                collection_name="segments",
                points_selector=models.FilterSelector(filter=lib_filter),
                wait=True,
            )
        await q_index.aclose()
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()
