from __future__ import annotations

import math
from collections.abc import Sequence


def temporal_iou(pred: tuple[int, int], gt: tuple[int, int]) -> float:
    """Compute 1D temporal Intersection-over-Union for [start_ms, end_ms) spans."""
    inter_start = max(pred[0], gt[0])
    inter_end = min(pred[1], gt[1])
    inter = max(0, inter_end - inter_start)
    union = max(0, pred[1] - pred[0]) + max(0, gt[1] - gt[0]) - inter
    return inter / union if union > 0 else 0.0


def recall_at_k(
    predictions: Sequence[Sequence[tuple[int, int]]],
    ground_truths: Sequence[Sequence[tuple[int, int]]],
    k: int,
    iou_threshold: float = 0.5,
) -> float:
    """Fraction of positive queries where at least one top-k prediction matches a GT span."""
    positive_pairs = [
        (preds, gts) for preds, gts in zip(predictions, ground_truths, strict=True) if gts
    ]
    if not positive_pairs:
        return 0.0
    hits = 0
    for preds, gts in positive_pairs:
        top_k = preds[:k]
        if any(
            temporal_iou(pred, gt) >= iou_threshold
            for pred in top_k
            for gt in gts
        ):
            hits += 1
    return hits / len(positive_pairs)


def all_occurrence_f1(
    preds: Sequence[tuple[int, int]],
    gts: Sequence[tuple[int, int]],
    iou_threshold: float = 0.5,
) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) via greedy one-to-one IoU matching."""
    if not preds and not gts:
        return 1.0, 1.0, 1.0
    if not preds or not gts:
        return 0.0, 0.0, 0.0

    matched_gt: set[int] = set()
    tp = 0
    for pred in preds:
        best_idx = -1
        best_iou = iou_threshold
        for idx, gt in enumerate(gts):
            if idx in matched_gt:
                continue
            iou = temporal_iou(pred, gt)
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            matched_gt.add(best_idx)
            tp += 1

    precision = tp / len(preds)
    recall = tp / len(gts)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def count_accuracy(pred_counts: Sequence[int], gt_counts: Sequence[int]) -> float:
    """Exact match accuracy across count queries."""
    if not gt_counts:
        return 1.0
    matches = sum(1 for p, g in zip(pred_counts, gt_counts, strict=True) if p == g)
    return matches / len(gt_counts)


def negative_calibration(
    predictions: Sequence[Sequence[tuple[int, int]]],
    ground_truths: Sequence[Sequence[tuple[int, int]]],
) -> float:
    """Fraction of empty-GT queries that correctly abstain with zero predictions."""
    neg_pairs = [
        preds for preds, gts in zip(predictions, ground_truths, strict=True) if not gts
    ]
    if not neg_pairs:
        return 1.0
    return sum(1 for preds in neg_pairs if len(preds) == 0) / len(neg_pairs)


def latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Return p50 and p95 latencies in milliseconds."""
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(latencies_ms)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return float(ordered[idx])

    return {"p50_ms": _pct(0.50), "p95_ms": _pct(0.95)}
