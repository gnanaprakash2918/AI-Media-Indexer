"""Score each unique query once against distinct, revision-specific occurrences."""

import argparse
import json
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean

from .temporal import measure


def read(path):
    with Path(path).open(encoding="utf-8") as data:
        return [json.loads(line) for line in data]


def indexed(rows):
    result = {}
    for row in rows:
        key = row["query_id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("Invalid or repeated query")
        result[key] = row
    if not result:
        raise ValueError("Empty set")
    return result


def matches(hit, target, tolerance):
    if hit["start_ms"] >= hit["end_ms"] or target["start_ms"] >= target["end_ms"]:
        raise ValueError("Invalid interval")
    return (
        all(hit[name] == target[name] for name in ("video_id", "revision_id"))
        and max(abs(hit[name] - target[name]) for name in ("start_ms", "end_ms")) <= tolerance
    )


def per_question(truth, prediction, errors=None):
    gold = truth["accepted_occurrences"]
    tolerance = truth["tolerance_ms"]
    hits = prediction["ordered_hits"]
    if tolerance < 0 or prediction["status"] not in (
        "complete",
        "partial",
        "abstain",
        "failed",
        "insufficient_evidence",
        "no_match",
    ):
        raise ValueError("Invalid prediction")
    if prediction["status"] not in ("complete", "partial") and hits:
        raise ValueError("Unsupported hits")
    temporal, matched = measure(truth, prediction)
    if errors is not None:
        errors[truth["query_id"]] = matched
    if truth["expected_action"] == "abstain":
        return {
            "correct_abstention": float(
                not hits
                and prediction["status"] in ("abstain", "insufficient_evidence", "no_match")
            ),
            "false_positive": float(bool(hits)),
            "failed": float(prediction["status"] == "failed"),
        }
    if not gold:
        raise ValueError("Missing positive labels")
    # Augment the matching at each rank so an earlier broad match can be reassigned.
    owner: dict[int, int] = {}

    def claim(rank, seen):
        for i, event in enumerate(gold):
            if i in seen or not matches(hits[rank], event, tolerance):
                continue
            seen.add(i)
            if i not in owner or claim(owner[i], seen):
                owner[i] = rank
                return True
        return False

    ranks = [i + 1 for i in range(min(10, len(hits))) if claim(i, set())]
    metrics = {"recall@" + str(k): sum(rank <= k for rank in ranks) / len(gold) for k in (1, 5, 10)}
    metrics.update(
        mrr=1 / ranks[0] if ranks else 0.0,
        wrong_video=float(bool(hits) and hits[0]["video_id"] not in {e["video_id"] for e in gold}),
        abstained=float(not hits),
        failed=float(prediction["status"] == "failed"),
    )
    metrics["ndcg@10"] = sum(1 / log2(r + 1) for r in ranks) / sum(
        1 / log2(i + 2) for i in range(min(10, len(gold)))
    )
    return metrics | temporal


def paired(truth, predictions, *, errors=None):
    target = indexed(truth)
    predicted = indexed(predictions)
    if target.keys() != predicted.keys():
        raise ValueError("Prediction IDs do not match truth")
    return {k: per_question(t, predicted[k], errors) for k, t in target.items()}


def evaluate(truth, predictions):
    measurements = defaultdict(list)
    for scores in paired(truth, predictions).values():
        for k, value in scores.items():
            measurements[k].append(value)
    return {k: mean(values) for k, values in measurements.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(read(args.truth), read(args.predictions)), indent=2))
