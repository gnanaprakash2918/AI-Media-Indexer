from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from eval.metrics import (
    all_occurrence_f1,
    count_accuracy,
    latency_percentiles,
    negative_calibration,
    recall_at_k,
)
from eval.scale_benchmark import run_scale_benchmark


class GoldVideo(BaseModel):
    record_type: Literal["video"]
    video_id: str
    domain: str
    language: str
    duration_ms: int = Field(gt=0)


class GoldQuery(BaseModel):
    record_type: Literal["query"]
    query_id: str
    video_id: str
    query: str
    query_type: str
    gt_spans_ms: list[tuple[int, int]]
    expected_count: int | None = None
    modalities: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_spans(self) -> GoldQuery:
        for start_ms, end_ms in self.gt_spans_ms:
            if start_ms < 0 or end_ms <= start_ms:
                raise ValueError(f"Invalid span {(start_ms, end_ms)} in {self.query_id}")
        return self


def load_gold(path: Path) -> tuple[list[GoldVideo], list[GoldQuery]]:
    videos: list[GoldVideo] = []
    queries: list[GoldQuery] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        data = json.loads(line)
        if data.get("record_type") == "video":
            videos.append(GoldVideo.model_validate(data))
        else:
            queries.append(GoldQuery.model_validate(data))
    return videos, queries


def run_dry_eval(gold_path: Path) -> dict[str, object]:
    """Validate gold fixtures and run an oracle dry-run to verify metric plumbing."""
    videos, queries = load_gold(gold_path)
    preds = [q.gt_spans_ms for q in queries]
    gts = [q.gt_spans_ms for q in queries]
    f1s = [all_occurrence_f1(p, g)[2] for p, g in zip(preds, gts, strict=True)]
    count_queries = [q for q in queries if q.expected_count is not None]

    return {
        "mode": "dry-run",
        "videos": len(videos),
        "queries": len(queries),
        "recall_at_1": recall_at_k(preds, gts, k=1),
        "recall_at_5": recall_at_k(preds, gts, k=5),
        "mean_all_occurrence_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "count_accuracy": count_accuracy(
            [q.expected_count or 0 for q in count_queries],
            [q.expected_count or 0 for q in count_queries],
        ),
        "negative_calibration": negative_calibration(preds, gts),
        "latency": latency_percentiles([1.0 for _ in queries]),
    }


async def run_live_eval(gold_path: Path) -> dict[str, object]:
    """Run live hybrid retrieval against Postgres + Qdrant + EmbeddingGemma 2."""
    import time

    from apps.api.routes.search import SearchRequest, execute_hybrid_search
    from apps.worker.adapters import EmbeddingGemma2Adapter
    from packages.core.config import get_settings
    from packages.core.db import create_engine, create_session_factory
    from packages.core.storage import LocalObjectStore
    from packages.core.vector import QdrantVectorIndex

    settings = get_settings()
    videos, queries = load_gold(gold_path)
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    store = LocalObjectStore(settings.object_store_path)
    embedder = EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)

    preds: list[list[tuple[int, int]]] = []
    gts: list[list[tuple[int, int]]] = []
    latencies: list[float] = []
    pred_counts: list[int] = []
    gt_counts: list[int] = []

    try:
        for q in queries:
            t0 = time.perf_counter()
            res = await execute_hybrid_search(
                SearchRequest(query=q.query, limit=10),
                embedder=embedder,
                qdrant=qdrant,
                db_factory=factory,
                object_store=store,
                settings=settings,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds.append([(h.start_ms, h.end_ms) for h in res.hits])
            gts.append(q.gt_spans_ms)
            if q.expected_count is not None:
                c = res.exact_count if res.exact_count is not None else len(res.hits)
                pred_counts.append(c)
                gt_counts.append(q.expected_count)
    finally:
        await qdrant.close()
        await engine.dispose()

    f1s = [all_occurrence_f1(p, g)[2] for p, g in zip(preds, gts, strict=True)]
    return {
        "mode": "live",
        "videos": len(videos),
        "queries": len(queries),
        "recall_at_1": recall_at_k(preds, gts, k=1),
        "recall_at_5": recall_at_k(preds, gts, k=5),
        "mean_all_occurrence_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "count_accuracy": count_accuracy(pred_counts, gt_counts),
        "negative_calibration": negative_calibration(preds, gts),
        "latency": latency_percentiles(latencies),
    }


def main() -> int:
    import asyncio

    parser = argparse.ArgumentParser(description="Run AI-Media-Indexer benchmark suite")
    parser.add_argument("--gold", type=Path, default=Path("eval/gold.jsonl"))
    parser.add_argument("--mode", choices=["dry-run", "live", "scale"], default="dry-run")
    parser.add_argument(
        "--hours",
        type=float,
        default=100.0,
        help="Simulated library hours for scale mode",
    )
    parser.add_argument(
        "--events-per-hour",
        type=int,
        default=180,
        help="Events per hour for scale mode",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional file path to write JSON report",
    )
    args = parser.parse_args()

    if args.mode == "live":
        report = asyncio.run(run_live_eval(args.gold))
    elif args.mode == "scale":
        report = run_scale_benchmark(hours=args.hours, events_per_hour=args.events_per_hour)
    else:
        report = run_dry_eval(args.gold)

    rendered = json.dumps(report, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
