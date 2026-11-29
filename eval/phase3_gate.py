from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from apps.worker.adapters.vllm import (
    DEFAULT_VLLM_ENDPOINT,
    DEFAULT_VLLM_MODEL,
    DEFAULT_VLM_MAX_CONCURRENCY,
    VLLMVLMAdapter,
)
from apps.worker.scheduler import StageMajorScheduler
from apps.worker.stages._common import enqueue_stage4_vlm, spans_overlap
from apps.worker.stages.s0_proxy import run_stage0_proxy
from packages.core.config import Settings
from packages.core.db.models import (
    ChunkState,
    Event,
    Library,
    ModelRun,
    SpeakerTurn,
    Video,
)
from packages.core.db.repos import ChunkSpec, enqueue_chunks
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import create_object_store

REQUIRED_CAPTION_KEYS = frozenset(
    {"visual_caption", "speaker_descriptions", "entities", "actions"}
)


def verify_speaker_binding_invariants(
    events: Sequence[Event],
    active_speakers_by_event: Mapping[UUID, Sequence[str]],
) -> dict[str, Any]:
    """Verify idle skipping, structured caption keys, and speaker-to-trait binding in P'_i."""
    violations: list[str] = []
    idle_checked = 0
    active_checked = 0
    speaker_bindings_checked = 0

    for ev in events:
        if ev.is_idle:
            idle_checked += 1
            if ev.caption_json:
                violations.append(f"Idle event {ev.id} unexpectedly has caption_json")
            if ev.combined_text:
                violations.append(f"Idle event {ev.id} unexpectedly has combined_text")
            continue

        active_checked += 1
        cjson = ev.caption_json or {}
        missing_keys = REQUIRED_CAPTION_KEYS - set(cjson.keys())
        if missing_keys:
            violations.append(f"Event {ev.id} missing caption_json keys: {sorted(missing_keys)}")

        if not str(cjson.get("visual_caption", "")).strip():
            violations.append(f"Event {ev.id} has empty visual_caption")

        spk_entries = cjson.get("speaker_descriptions") or []
        by_spk = {
            str(item.get("speaker_id", "")): item
            for item in spk_entries
            if isinstance(item, dict)
        }

        for spk_id in active_speakers_by_event.get(ev.id, ()):
            speaker_bindings_checked += 1
            entry = by_spk.get(spk_id)
            if entry is None:
                violations.append(f"Event {ev.id} missing speaker_id {spk_id!r} in speaker_descriptions")
                continue
            traits = str(entry.get("visual_traits", "")).strip()
            if not traits:
                violations.append(f"Event {ev.id} speaker {spk_id!r} has empty visual_traits")
            if spk_id not in ev.combined_text:
                violations.append(f"Event {ev.id} missing speaker {spk_id!r} in combined_text")
            elif traits and traits not in ev.combined_text:
                violations.append(f"Event {ev.id} missing visual_traits for {spk_id!r} in combined_text")

    return {
        "passed": len(violations) == 0,
        "idle_checked": idle_checked,
        "active_checked": active_checked,
        "speaker_bindings_checked": speaker_bindings_checked,
        "violations": violations,
    }


def project_8hour_indexing_hours(
    media_duration_ms: int,
    total_pipeline_seconds: float,
) -> float:
    """Project total wall-clock hours to index 8 hours of media at the observed RTF."""
    if media_duration_ms <= 0:
        return 0.0
    rtf = total_pipeline_seconds / (media_duration_ms / 1000.0)
    return round(rtf * 8.0, 3)


async def run_phase3_gate(
    video_path: Path | None = None,
    *,
    endpoint: str = DEFAULT_VLLM_ENDPOINT,
    model_name: str = DEFAULT_VLLM_MODEL,
    max_concurrency: int = DEFAULT_VLM_MAX_CONCURRENCY,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Verify vLLM readiness and optionally run Stages 0->4 end-to-end against a video."""
    cfg = settings or Settings()
    async with VLLMVLMAdapter(
        endpoint=endpoint,
        model_name=model_name,
        max_concurrency=max_concurrency,
    ) as adapter:
        healthy = await adapter.health_check()
        models = await adapter.list_models() if healthy else []

    out: dict[str, Any] = {
        "vllm_endpoint": endpoint,
        "vllm_healthy": healthy,
        "vllm_models": models,
    }
    if not healthy:
        raise RuntimeError(
            f"vLLM endpoint {endpoint} is unreachable or returned no models. "
            "Start vLLM via `docker compose --profile vlm up -d` first."
        )
    if video_path is None:
        return out

    engine = create_engine(cfg.postgres_dsn)
    factory = create_session_factory(engine)
    store = create_object_store(cfg)
    lib_id = uuid.uuid4()
    vid_id = uuid.uuid4()
    source_key = f"videos/{vid_id}/source{video_path.suffix or '.mp4'}"

    t_start = time.perf_counter()
    try:
        await store.put_file(source_key, video_path, content_type="video/mp4")
        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"p3-gate-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    title=video_path.name,
                    source_uri=source_key,
                    content_hash=f"p3-gate-{vid_id}",
                    duration_ms=0,
                    status="queued",
                )
            )
            await session.flush()
            await enqueue_chunks(session, vid_id, [ChunkSpec(chunk_idx=0, stage="s0_proxy")])

        async with session_scope(factory) as session:
            s0 = await run_stage0_proxy(session, store, vid_id)
            chunk_row = await session.scalar(
                select(ChunkState).where(
                    ChunkState.video_id == vid_id, ChunkState.stage == "s0_proxy"
                )
            )
            if chunk_row is not None:
                chunk_row.status = "done"

        scheduler = StageMajorScheduler(
            session_factory=factory,
            object_store=store,
            settings=cfg,
            reclaim_stale_seconds=None,
        )
        # Drain Stages 1a, 1b, 2 first (so GPU is free for vLLM or exclusive stage)
        await scheduler.run_once()

        async with session_scope(factory) as session:
            await enqueue_stage4_vlm(session, vid_id)

        t_s4_start = time.perf_counter()
        s4_stats = await scheduler.run_once()
        t_s4 = time.perf_counter() - t_s4_start
        total_elapsed = time.perf_counter() - t_start

        async with session_scope(factory) as session:
            events = list(
                (
                    await session.scalars(
                        select(Event).where(Event.video_id == vid_id).order_by(Event.event_idx.asc())
                    )
                ).all()
            )
            turns = list(
                (await session.scalars(select(SpeakerTurn).where(SpeakerTurn.video_id == vid_id))).all()
            )
            run_row = await session.scalar(
                select(ModelRun)
                .where(ModelRun.video_id == vid_id, ModelRun.stage == "s4_vlm")
                .order_by(ModelRun.created_at.desc())
                .limit(1)
            )

            active_speakers_map: dict[UUID, list[str]] = {}
            for ev in events:
                es = int(ev.span.lower or 0)
                ee = int(ev.span.upper or 0)
                spks = list(
                    dict.fromkeys(
                        t.speaker_cluster_id
                        for t in turns
                        if spans_overlap(es, ee, int(t.span.lower or 0), int(t.span.upper or 0))
                    )
                )
                active_speakers_map[ev.id] = spks

            invariants = verify_speaker_binding_invariants(events, active_speakers_map)

        out.update(
            {
                "video_id": str(vid_id),
                "duration_ms": s0.probe.duration_ms,
                "stage4_seconds": round(t_s4, 3),
                "total_seconds": round(total_elapsed, 3),
                "projected_8h_indexing_hours": project_8hour_indexing_hours(
                    s0.probe.duration_ms, total_elapsed
                ),
                "s4_processed": s4_stats.processed.get("s4_vlm", 0),
                "s4_metrics": run_row.metrics if run_row is not None else {},
                "invariants": invariants,
            }
        )
        return out
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Gate runner")
    parser.add_argument("--endpoint", default=DEFAULT_VLLM_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_VLLM_MODEL)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_VLM_MAX_CONCURRENCY)
    parser.add_argument("--video", type=Path, help="Optional video file for full Stages 0-4 gate")
    args = parser.parse_args()

    result = asyncio.run(
        run_phase3_gate(
            args.video,
            endpoint=args.endpoint,
            model_name=args.model,
            max_concurrency=args.concurrency,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
