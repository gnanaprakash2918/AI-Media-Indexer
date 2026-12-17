from __future__ import annotations

from pathlib import Path

from eval.metrics import (
    all_occurrence_f1,
    count_accuracy,
    latency_percentiles,
    negative_calibration,
    recall_at_k,
    temporal_iou,
)
from eval.run import load_gold, run_dry_eval


def test_temporal_iou_and_recall() -> None:
    assert temporal_iou((1000, 3000), (2000, 4000)) == 1000 / 3000
    assert temporal_iou((0, 1000), (2000, 3000)) == 0.0
    preds = [[(1000, 3000), (5000, 6000)], [(0, 500)]]
    gts = [[(1100, 2900)], []]
    assert recall_at_k(preds, gts, k=1) == 1.0
    assert negative_calibration(preds, gts) == 0.0


def test_all_occurrence_f1_and_counts() -> None:
    p, r, f1 = all_occurrence_f1(
        [(5000, 8000), (45000, 48000)],
        [(5000, 8000), (45000, 48000)],
    )
    assert (p, r, f1) == (1.0, 1.0, 1.0)
    assert count_accuracy([2, 0], [2, 1]) == 0.5
    pct = latency_percentiles([10.0, 20.0, 30.0, 100.0])
    assert pct["p50_ms"] == 20.0
    assert pct["p95_ms"] == 100.0


def test_gold_jsonl_and_dry_run() -> None:
    gold_path = Path("eval/gold.jsonl")
    videos, queries = load_gold(gold_path)
    assert len(videos) == 3
    assert len(queries) == 6
    report = run_dry_eval(gold_path)
    assert report["recall_at_1"] == 1.0
    assert report["negative_calibration"] == 1.0
