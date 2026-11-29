from __future__ import annotations

import argparse
import asyncio
import json
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import select

from apps.worker.scheduler import StageMajorScheduler
from apps.worker.stages.s0_proxy import run_stage0_proxy
from packages.core.config import Settings
from packages.core.db.models import ChunkState, Event, Library, Video
from packages.core.db.repos import ChunkSpec, enqueue_chunks
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import create_object_store


def normalize_transcript(text: str) -> list[str]:
    """Normalize Unicode (NFC) and split into lowercase tokens for WER calculation."""
    normalized = unicodedata.normalize("NFC", text).strip().lower()
    if not normalized:
        return []
    return normalized.split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) via token-level Levenshtein distance."""
    ref_tokens = normalize_transcript(reference)
    hyp_tokens = normalize_transcript(hypothesis)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0

    n = len(ref_tokens)
    m = len(hyp_tokens)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp_tokens[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / n


def evaluate_tamil_wer(
    manifest_path: Path,
    asr_transcribe_fn: Any,
) -> dict[str, Any]:
    """Evaluate Tamil ASR WER across a JSONL manifest of {audio_path, reference_text, language}."""
    total_edits = 0
    total_ref_words = 0
    per_item: list[dict[str, Any]] = []

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            if item.get("language") not in {"ta", "tamil", None}:
                continue
            audio_path = str(item["audio_path"])
            ref_text = str(item["reference_text"])
            segments = asr_transcribe_fn(audio_path, language="ta")
            hyp_text = " ".join(str(s.get("text", "")).strip() for s in segments).strip()

            ref_tokens = normalize_transcript(ref_text)
            wer = word_error_rate(ref_text, hyp_text)
            edits = round(wer * len(ref_tokens))
            total_edits += edits
            total_ref_words += len(ref_tokens)
            per_item.append(
                {
                    "audio_path": audio_path,
                    "ref_words": len(ref_tokens),
                    "wer": round(wer, 4),
                }
            )

    overall_wer = (total_edits / total_ref_words) if total_ref_words > 0 else 0.0
    return {
        "items": len(per_item),
        "total_ref_words": total_ref_words,
        "wer": round(overall_wer, 4),
        "details": per_item,
    }


async def run_stages_0_to_2_benchmark(
    video_path: Path,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run a local video through Stages 0 -> 1a/1b -> 2 and report timing + idle stats."""
    cfg = settings or Settings()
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
            session.add(Library(id=lib_id, name=f"gate-lib-{lib_id}"))
            await session.flush()
            session.add(
                Video(
                    id=vid_id,
                    library_id=lib_id,
                    title=video_path.name,
                    source_uri=source_key,
                    content_hash=f"gate-{vid_id}",
                    duration_ms=0,
                    status="queued",
                )
            )
            await session.flush()
            await enqueue_chunks(
                session, vid_id, [ChunkSpec(chunk_idx=0, stage="s0_proxy")]
            )

        t0 = time.perf_counter()
        async with session_scope(factory) as session:
            s0 = await run_stage0_proxy(session, store, vid_id)
            chunk_row = await session.scalar(
                select(ChunkState).where(
                    ChunkState.video_id == vid_id, ChunkState.stage == "s0_proxy"
                )
            )
            if chunk_row is not None:
                chunk_row.status = "done"
        t_s0 = time.perf_counter() - t0

        t_sched_start = time.perf_counter()
        scheduler = StageMajorScheduler(
            session_factory=factory,
            object_store=store,
            settings=cfg,
            reclaim_stale_seconds=None,
        )
        stats = await scheduler.run_once()
        t_sched = time.perf_counter() - t_sched_start

        async with session_scope(factory) as session:
            events = list(
                (await session.scalars(select(Event).where(Event.video_id == vid_id))).all()
            )
            idle_ms = sum(
                int(e.span.upper or 0) - int(e.span.lower or 0)
                for e in events
                if e.is_idle
            )
            active_ms = sum(
                int(e.span.upper or 0) - int(e.span.lower or 0)
                for e in events
                if not e.is_idle
            )

        total_elapsed = time.perf_counter() - t_start
        return {
            "video_id": str(vid_id),
            "duration_ms": s0.probe.duration_ms,
            "stage0_seconds": round(t_s0, 3),
            "stages_1_2_seconds": round(t_sched, 3),
            "total_seconds": round(total_elapsed, 3),
            "under_1_hour": total_elapsed < 3600.0,
            "processed": stats.processed,
            "failed": stats.failed,
            "total_events": len(events),
            "idle_events": sum(1 for e in events if e.is_idle),
            "active_events": sum(1 for e in events if not e.is_idle),
            "idle_ms": idle_ms,
            "active_ms": active_ms,
        }
    finally:
        async with session_scope(factory) as session:
            lib = await session.get(Library, lib_id)
            if lib is not None:
                await session.delete(lib)
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Gate runner")
    parser.add_argument("--video", type=Path, help="Video file to benchmark Stages 0-2")
    parser.add_argument(
        "--tamil-manifest",
        type=Path,
        help="Optional JSONL manifest for Tamil ASR WER measurement",
    )
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.video is not None:
        out["benchmark"] = asyncio.run(run_stages_0_to_2_benchmark(args.video))
    if args.tamil_manifest is not None:
        from apps.worker.adapters.asr import FasterWhisperASRAdapter

        asr = FasterWhisperASRAdapter()
        try:
            out["tamil_wer"] = evaluate_tamil_wer(
                args.tamil_manifest,
                lambda p, language=None: asr.transcribe_audio(p, language=language),
            )
        finally:
            asr.unload()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
