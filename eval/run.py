from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator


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
    start_errs = [abs(p[0] - g[0]) / 1000.0 for p, g in zip(top_predictions, ground_truths, strict=True)]
    end_errs = [abs(p[1] - g[1]) / 1000.0 for p, g in zip(top_predictions, ground_truths, strict=True)]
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


def vector_ram_per_video_hour_mb(total_vector_ram_mb: float, total_video_hours: float) -> float:
    if total_video_hours <= 0:
        return 0.0
    return total_vector_ram_mb / total_video_hours


def validate_gold_jsonl(path: Path) -> dict[str, Any]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold evaluation harness")
    parser.add_argument("--gold", type=Path, default=Path("eval/gold.jsonl"))
    parser.add_argument("--dry-run", action="store_true", help="Validate gold JSONL schema only")
    args = parser.parse_args()

    summary = validate_gold_jsonl(args.gold)
    print(json.dumps({"status": "ok", "dry_run": args.dry_run, **summary}))


if __name__ == "__main__":
    main()
