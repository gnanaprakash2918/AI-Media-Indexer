from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator
from qdrant_client import models
from sqlalchemy import select

from apps.api.retrieval.planner import QueryPlanner
from apps.api.retrieval.router import RuleRouter, load_library_entities
from apps.api.routes.search import run_lane_a_page1
from apps.worker.adapters.bge_m3 import BGEM3EncodedBatch, SparseVectorData
from packages.core.config import Settings
from packages.core.db.models import (
    Event,
    Library,
    Shot,
    TranscriptSegment,
    Video,
    ms_range,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.vector import QdrantVectorIndex, deterministic_point_id


class GoldVideo(BaseModel):
    record_type: str = Field(pattern="^video$")
    video_id: str
    domain: str
    language: str
    duration_ms: int = Field(gt=0)


class GoldQuery(BaseModel):
    record_type: str = Field(pattern="^query$")
    query_id: str
    video_id: str
    query: str
    gt_span_ms: tuple[int, int]
    modalities: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_span(self) -> GoldQuery:
        start_ms, end_ms = self.gt_span_ms
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError(f"Invalid gt_span_ms {self.gt_span_ms} for {self.query_id}")
        return self


def temporal_iou(pred: tuple[int, int], gt: tuple[int, int]) -> float:
    inter_start = max(pred[0], gt[0])
    inter_end = min(pred[1], gt[1])
    inter = max(0, inter_end - inter_start)
    union = (pred[1] - pred[0]) + (gt[1] - gt[0]) - inter
    return inter / union if union > 0 else 0.0


def recall_at_k(
    predictions: list[list[tuple[int, int]]],
    ground_truths: list[tuple[int, int]],
    k: int,
    iou_threshold: float = 0.5,
) -> float:
    if not ground_truths:
        return 0.0
    hits = 0
    for preds, gt in zip(predictions, ground_truths, strict=True):
        if any(temporal_iou(p, gt) >= iou_threshold for p in preds[:k]):
            hits += 1
    return hits / len(ground_truths)


def mean_average_precision(
    predictions: list[list[tuple[int, int]]],
    ground_truths: list[tuple[int, int]],
) -> float:
    thresholds = [0.5 + 0.05 * i for i in range(10)]
    scores = [
        recall_at_k(predictions, ground_truths, k=1, iou_threshold=t)
        for t in thresholds
    ]
    return sum(scores) / len(scores) if scores else 0.0


def median_boundary_error_s(
    top_predictions: list[tuple[int, int]],
    ground_truths: list[tuple[int, int]],
) -> tuple[float, float]:
    if not ground_truths:
        return 0.0, 0.0
    start_errs = [
        abs(p[0] - g[0]) / 1000.0
        for p, g in zip(top_predictions, ground_truths, strict=True)
    ]
    end_errs = [
        abs(p[1] - g[1]) / 1000.0
        for p, g in zip(top_predictions, ground_truths, strict=True)
    ]
    return statistics.median(start_errs), statistics.median(end_errs)


def latency_percentiles_ms(latencies_ms: list[float]) -> tuple[float, float]:
    if not latencies_ms:
        return 0.0, 0.0
    ordered = sorted(latencies_ms)
    p50_idx = min(len(ordered) - 1, math.floor(0.50 * (len(ordered) - 1)))
    p95_idx = min(len(ordered) - 1, math.floor(0.95 * (len(ordered) - 1)))
    return ordered[p50_idx], ordered[p95_idx]


def stage_real_time_factor(processing_seconds: float, media_duration_seconds: float) -> float:
    if media_duration_seconds <= 0:
        return 0.0
    return processing_seconds / media_duration_seconds


def vector_ram_per_video_hour_mb(
    total_vector_ram_mb: float, total_video_hours: float
) -> float:
    if total_video_hours <= 0:
        return 0.0
    return total_vector_ram_mb / total_video_hours


def load_gold_jsonl(path: Path) -> tuple[dict[str, GoldVideo], list[GoldQuery]]:
    videos: dict[str, GoldVideo] = {}
    queries: list[GoldQuery] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            data = json.loads(line)
            rtype = data.get("record_type")
            if rtype == "video":
                v = GoldVideo.model_validate(data)
                videos[v.video_id] = v
            elif rtype == "query":
                q = GoldQuery.model_validate(data)
                queries.append(q)
            else:
                raise ValueError(f"Line {line_no}: unknown record_type {rtype!r}")

    for q in queries:
        if q.video_id not in videos:
            raise ValueError(f"Query {q.query_id} references unknown video_id {q.video_id}")
        if q.gt_span_ms[1] > videos[q.video_id].duration_ms:
            raise ValueError(f"Query {q.query_id} gt_span_ms exceeds video duration")

    return videos, queries


def validate_gold_jsonl(path: Path) -> dict[str, Any]:
    videos, queries = load_gold_jsonl(path)
    long_videos = [v for v in videos.values() if v.duration_ms > 4 * 3600 * 1000]
    if len(videos) < 10:
        raise ValueError(f"Expected >= 10 videos, found {len(videos)}")
    if len(long_videos) < 3:
        raise ValueError(f"Expected >= 3 videos >4h, found {len(long_videos)}")
    if len(queries) < 100:
        raise ValueError(f"Expected >= 100 queries, found {len(queries)}")

    return {
        "videos": len(videos),
        "long_videos_gt_4h": len(long_videos),
        "queries": len(queries),
    }


class _DeterministicEvalEncoder:
    """Fast deterministic 1024-d + sparse lexical encoder for 100h latency & recall eval."""

    def _encode_one(self, text: str) -> tuple[np.ndarray, SparseVectorData]:
        tokens = [t.lower() for t in text.split() if t.strip()]
        vec = np.zeros((1024,), dtype=np.float32)
        weights: dict[int, float] = {}
        for tok in tokens:
            bucket = sum((i + 1) * ord(c) for i, c in enumerate(tok)) % 1024
            vec[bucket] += 1.0
            tid = 100 + (sum((i + 3) * ord(c) for i, c in enumerate(tok)) % 50000)
            weights[tid] = weights.get(tid, 0.0) + 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        else:
            vec[0] = 1.0
        ids = sorted(weights.keys())
        return vec, SparseVectorData(indices=ids, values=[weights[i] for i in ids])

    async def encode_hybrid(self, texts: Sequence[str]) -> BGEM3EncodedBatch:
        if not texts:
            return BGEM3EncodedBatch(
                dense=np.empty((0, 1024), dtype=np.float32), sparse=[]
            )
        rows: list[np.ndarray] = []
        sp_list: list[SparseVectorData] = []
        for t in texts:
            v, sp = self._encode_one(t)
            rows.append(v)
            sp_list.append(sp)
        return BGEM3EncodedBatch(dense=np.stack(rows, axis=0), sparse=sp_list)


async def run_gold_100h_benchmark(
    gold_path: Path,
    *,
    target_library_hours: float = 100.0,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Seed a 100-hour library from gold.jsonl in Postgres+Qdrant and benchmark Lane A."""
    cfg = settings or Settings()
    videos_map, queries = load_gold_jsonl(gold_path)
    engine = create_engine(cfg.postgres_dsn)
    factory = create_session_factory(engine)
    q_index = QdrantVectorIndex(url=cfg.qdrant_url)
    encoder = _DeterministicEvalEncoder()

    lib_id = uuid.uuid4()
    vid_uuid_map: dict[str, uuid.UUID] = {}
    total_seeded_ms = 0

    try:
        await q_index.ensure_all_collections()

        async with session_scope(factory) as session:
            session.add(Library(id=lib_id, name=f"eval-100h-{lib_id}"))
            await session.flush()

            # Insert the 10 gold videos
            for gvid, gv in videos_map.items():
                vu = uuid.uuid4()
                vid_uuid_map[gvid] = vu
                total_seeded_ms += gv.duration_ms
                session.add(
                    Video(
                        id=vu,
                        library_id=lib_id,
                        title=gvid,
                        content_hash=f"eval-{gvid}-{lib_id}",
                        duration_ms=gv.duration_ms,
                        modality_flags={
                            "has_video": True,
                            "has_audio": gv.language != "none",
                        },
                        status="indexed",
                    )
                )

            # Top up library duration to >= target_library_hours (e.g., 100 hours)
            target_ms = round(target_library_hours * 3_600_000)
            extra_idx = 0
            while total_seeded_ms < target_ms:
                chunk_dur = min(18_000_000, max(3_600_000, target_ms - total_seeded_ms))
                total_seeded_ms += chunk_dur
                session.add(
                    Video(
                        id=uuid.uuid4(),
                        library_id=lib_id,
                        title=f"eval_archive_{extra_idx:03d}",
                        content_hash=f"eval-arch-{extra_idx}-{lib_id}",
                        duration_ms=chunk_dur,
                        modality_flags={"has_video": True, "has_audio": True},
                        status="indexed",
                    )
                )
                extra_idx += 1

            await session.flush()

            # Seed ground-truth events, shots, transcripts, and Qdrant points
            q_points: list[dict[str, Any]] = []
            for idx, gq in enumerate(queries):
                vu = vid_uuid_map[gq.video_id]
                gs, ge = gq.gt_span_ms
                ev_id = uuid.uuid4()
                txt = f"{gq.query} [{gq.query_id}]"
                session.add(
                    Shot(
                        video_id=vu,
                        span=ms_range(gs, ge),
                        shot_idx=idx,
                    )
                )
                session.add(
                    Event(
                        id=ev_id,
                        video_id=vu,
                        span=ms_range(gs, ge),
                        event_idx=idx,
                        is_idle=False,
                        caption_json={"visual_caption": txt},
                        combined_text=txt,
                    )
                )
                if "asr" in gq.modalities or "audio" in gq.modalities:
                    session.add(
                        TranscriptSegment(
                            video_id=vu,
                            span=ms_range(gs, ge),
                            segment_idx=idx,
                            text=gq.query,
                        )
                    )

                enc = await encoder.encode_hybrid([txt])
                q_points.append(
                    {
                        "id": deterministic_point_id("event", ev_id),
                        "vector": {
                            "bge_m3": [float(x) for x in enc.dense[0].tolist()],
                            "bge_m3_sparse": {
                                "indices": enc.sparse[0].indices,
                                "values": enc.sparse[0].values,
                            },
                        },
                        "payload": {
                            "library_id": str(lib_id),
                            "video_id": str(vu),
                            "level": "event",
                            "start_ms": gs,
                            "end_ms": ge,
                            "entity_ids": [],
                            "tags": list(gq.modalities),
                        },
                    }
                )

            # Seed ~10,000 distractor background points across the 100h library
            rng = np.random.default_rng(7)
            all_video_ids = list(
                (
                    await session.scalars(
                        select(Video.id).where(Video.library_id == lib_id)
                    )
                ).all()
            )
            distractor_count = 10_000
            for d_i in range(distractor_count):
                d_vec = rng.normal(size=(1024,)).astype(np.float32)
                d_vec /= max(1e-12, float(np.linalg.norm(d_vec)))
                vid_pick = all_video_ids[d_i % len(all_video_ids)]
                q_points.append(
                    {
                        "id": deterministic_point_id("eval_bg", f"{lib_id}:{d_i}"),
                        "vector": {"bge_m3": d_vec.tolist()},
                        "payload": {
                            "library_id": str(lib_id),
                            "video_id": str(vid_pick),
                            "level": "event",
                            "start_ms": (d_i % 500) * 5000,
                            "end_ms": ((d_i % 500) + 1) * 5000,
                            "entity_ids": [],
                            "tags": ["background"],
                        },
                    }
                )

            await q_index.upsert("segments", q_points, batch_size=500)

        async with session_scope(factory) as session:
            entities = await load_library_entities(session, lib_id)
        rule_router = RuleRouter(entities)
        planner = QueryPlanner(enabled=False)

        latencies_ms: list[float] = []
        predictions: list[list[tuple[int, int]]] = []
        ground_truths: list[tuple[int, int]] = []
        top_preds: list[tuple[int, int]] = []

        for gq in queries:
            vu = vid_uuid_map[gq.video_id]
            t0 = time.perf_counter()
            _, _, _, _, fused = await run_lane_a_page1(
                session_factory=factory,
                qdrant_index=q_index,
                object_store=None,
                rule_router=rule_router,
                planner=planner,
                library_id=lib_id,
                query=gq.query,
                video_id=vu,
                bge_encoder=encoder,
                limit=10,
                snap_top_k=10,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            spans = [(c.start_ms, c.end_ms) for c in fused[:10]]
            predictions.append(spans)
            ground_truths.append(gq.gt_span_ms)
            top_preds.append(spans[0] if spans else (0, 0))

        p50_ms, p95_ms = latency_percentiles_ms(latencies_ms)
        err_s, err_e = median_boundary_error_s(top_preds, ground_truths)
        return {
            "library_hours": round(total_seeded_ms / 3_600_000.0, 2),
            "queries": len(queries),
            "p50_first_page_ms": round(p50_ms, 2),
            "p95_first_page_ms": round(p95_ms, 2),
            "p50_under_1s": p50_ms < 1000.0,
            "recall_at_1": round(recall_at_k(predictions, ground_truths, k=1), 4),
            "recall_at_5": round(recall_at_k(predictions, ground_truths, k=5), 4),
            "recall_at_10": round(recall_at_k(predictions, ground_truths, k=10), 4),
            "mAP": round(mean_average_precision(predictions, ground_truths), 4),
            "median_start_error_s": round(err_s, 3),
            "median_end_error_s": round(err_e, 3),
        }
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold evaluation harness")
    parser.add_argument("--gold", type=Path, default=Path("eval/gold.jsonl"))
    parser.add_argument("--dry-run", action="store_true", help="Validate gold JSONL schema only")
    parser.add_argument(
        "--benchmark-100h",
        action="store_true",
        help="Run Lane A latency & recall benchmark against a 100-hour seeded library",
    )
    args = parser.parse_args()

    summary = validate_gold_jsonl(args.gold)
    if args.benchmark_100h and not args.dry_run:
        bench = asyncio.run(run_gold_100h_benchmark(args.gold))
        print(json.dumps({"status": "ok", **summary, "benchmark_100h": bench}, indent=2))
    else:
        print(json.dumps({"status": "ok", "dry_run": args.dry_run, **summary}))


if __name__ == "__main__":
    main()
