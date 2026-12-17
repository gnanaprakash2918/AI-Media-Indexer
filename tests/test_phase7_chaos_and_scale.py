from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import httpx
import pytest
from PIL import Image

from apps.worker.adapters.vllm_client import VLLMGemmaClient
from apps.worker.media.probe import probe_media
from eval.scale_benchmark import run_scale_benchmark
from packages.core.db import (
    StageRun,
    Video,
    claim_next_stage_run,
    complete_stage_run,
    create_engine,
    create_session_factory,
    enqueue_stage_run,
    reap_expired_leases,
    session_scope,
)
from packages.core.vector import deterministic_point_id
from scripts.download_models import build_env_overrides, run_download, select_models


def test_scale_benchmark_and_pareto_100_hours(tmp_path: Path) -> None:
    report = run_scale_benchmark(hours=100.0, events_per_hour=180, queries=20, seed=7)
    assert report["mode"] == "scale"
    assert report["total_events"] == 18000
    assert report["point_construction_events_per_sec"] > 0

    pareto = report["pareto"]
    assert len(pareto) == 8  # 4 MRL dims x 2 quantization modes

    fp32_768 = next(p for p in pareto if p["dim"] == 768 and p["quantization"] == "float32")
    int8_768 = next(p for p in pareto if p["dim"] == 768 and p["quantization"] == "int8")
    int8_128 = next(p for p in pareto if p["dim"] == 128 and p["quantization"] == "int8")

    assert fp32_768["recall_at_5_vs_oracle"] == 1.0
    assert int8_768["compression_ratio"] == 4.0
    assert int8_768["recall_at_5_vs_oracle"] >= 0.90
    assert int8_128["compression_ratio"] > int8_768["compression_ratio"]

    out_json = tmp_path / "scale_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.run",
            "--mode",
            "scale",
            "--hours",
            "10",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["total_events"] == 1800


@pytest.mark.asyncio
async def test_vllm_restart_retry_chaos() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            return httpx.Response(503, json={"error": "vLLM restarting"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "caption": "Speaker walks onto stage",
                                    "actions": ["walking"],
                                    "objects": ["microphone"],
                                    "entities": ["Speaker"],
                                    "shot_type": "wide",
                                    "cinematography": "static",
                                    "moderation_flags": [],
                                    "uncertainty": None,
                                }
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        vlm = VLLMGemmaClient(
            base_url="http://localhost:8001/v1",
            model="google/gemma-4-12b",
            max_retries=2,
            retry_delay_s=0.01,
            client=http_client,
        )
        res = await vlm.analyze_event(
            frames=[Image.new("RGB", (64, 64), (10, 20, 30))],
            transcript="Good morning everyone",
        )
    assert attempts == 3
    assert res.caption == "Speaker walks onto stage"
    assert res.entities == ["Speaker"]


@pytest.mark.asyncio
async def test_vllm_outage_stops_after_max_retries() -> None:
    attempts = 0

    def always_down(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="Service Unavailable")

    transport = httpx.MockTransport(always_down)
    async with httpx.AsyncClient(transport=transport) as http_client:
        vlm = VLLMGemmaClient(
            base_url="http://localhost:8001/v1",
            max_retries=1,
            retry_delay_s=0.01,
            client=http_client,
        )
        with pytest.raises(httpx.HTTPStatusError):
            await vlm.analyze_event(frames=[], transcript="test")
    assert attempts == 2


@pytest.mark.asyncio
async def test_corrupt_media_chaos_fails_cleanly(tmp_path: Path) -> None:
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe not installed on PATH")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"NOT_A_VALID_MP4_HEADER_00000000")
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        await probe_media(corrupt)


def test_model_downloader_dry_run_and_env_overrides(tmp_path: Path) -> None:
    gpu_models = select_models(profile="balanced-gpu")
    keys = {m.key for m in gpu_models}
    assert {"vlm-12b", "embed", "asr-turbo", "diarize", "yolo", "insightface", "ocr"} <= keys

    env = build_env_overrides(gpu_models, models_dir=tmp_path, local_layout=True)
    assert env["EMBEDDING_DIM"] == "768"
    assert env["EMBEDDING_DTYPE"] == "bfloat16"
    assert env["EMBEDDING_MODEL"] == str((tmp_path / "embed").resolve())
    assert env["VLLM_MODEL"] == str((tmp_path / "vlm-12b").resolve())

    no_vlm = select_models(profile="max-accuracy", skip_vlm=True)
    assert all(m.kind != "vllm" for m in no_vlm)

    out = run_download(
        argparse.Namespace(
            profile="balanced-gpu",
            all=False,
            models_dir=tmp_path,
            use_hf_cache=False,
            skip_vlm=False,
            hf_token=None,
            dry_run=True,
            verify_only=False,
        )
    )
    assert out["mode"] == "dry-run"
    assert out["recommended_env"]["EMBEDDING_DTYPE"] == "bfloat16"


@pytest.mark.asyncio
async def test_postgres_multi_stage_chaos_recovery_and_idempotent_points() -> None:
    if os.getenv("RUN_PG_TESTS") != "1":
        pytest.skip("Set RUN_PG_TESTS=1 with running Postgres to execute chaos DB tests")

    dsn = os.getenv(
        "POSTGRES_DSN",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/ai_media",
    )
    engine = create_engine(dsn)
    factory = create_session_factory(engine)
    vid = uuid.uuid4()
    ev_id = uuid.uuid4()
    try:
        async with session_scope(factory) as session:
            session.add(Video(id=vid, title="chaos-vid", content_hash=f"chaos-{vid}"))
            await session.flush()
            run = await enqueue_stage_run(session, video_id=vid, stage="s1_core_index")
            run_id = run.id

        # Worker A crashes immediately after claiming with 0s lease
        async with session_scope(factory) as session:
            claimed = await claim_next_stage_run(
                session, worker_id="chaos-dead-1", stages=["s1_core_index"], lease_seconds=0
            )
            assert claimed is not None and claimed.id == run_id

        async with session_scope(factory) as session:
            reaped = await reap_expired_leases(session)
            assert reaped >= 1

        # Worker B reclaims and succeeds; Qdrant point IDs stay deterministic across attempts
        p_attempt_1 = deterministic_point_id(vid, "event", ev_id)
        async with session_scope(factory) as session:
            reclaimed = await claim_next_stage_run(
                session, worker_id="chaos-live-2", stages=["s1_core_index"], lease_seconds=60
            )
            assert reclaimed is not None and reclaimed.attempt == 2
            p_attempt_2 = deterministic_point_id(vid, "event", ev_id)
            assert p_attempt_1 == p_attempt_2
            ok = await complete_stage_run(
                session,
                run_id=reclaimed.id,
                worker_id="chaos-live-2",
                result_json={"events_indexed": 1},
                outbox_event_type="s1_core_index.completed",
            )
            assert ok is True
    finally:
        async with session_scope(factory) as session:
            from sqlalchemy import delete

            await session.execute(delete(StageRun).where(StageRun.video_id == vid))
            await session.execute(delete(Video).where(Video.id == vid))
        await engine.dispose()
