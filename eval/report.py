"""Report all occurrences and timing distributions, including failures and misses."""

import argparse
import json
from collections import defaultdict
from math import ceil, isfinite
from statistics import mean

from .score import indexed, paired, read


def distribution(values):
    values = sorted(values)
    result = {"count": len(values)}
    for p in (50, 95, 99):
        result[f"p{p}"] = values[ceil(len(values) * p / 100) - 1] if values else None
    return result


def report(truth, predictions):
    labels = indexed(truth)
    output = indexed(predictions)
    errors = {}
    scores = paired(labels.values(), output.values(), errors=errors)
    slices = {group: defaultdict(list) for group in ("locale", "modalities", "intent")}
    for q, row in labels.items():
        channels = row.get("modalities", [])
        if not isinstance(channels, list) or not all(isinstance(k, str) for k in channels):
            raise ValueError("Invalid modalities")
        slices["modalities"]["+".join(sorted(set(channels))) or "unknown"].append(q)
        for name in ("locale", "intent"):
            slices[name][row.get(name) or "unknown"].append(q)
        if "elapsed_ms" in output[q]:
            ms = output[q]["elapsed_ms"]
            if type(ms) not in (int, float) or not isfinite(ms) or ms < 0:
                raise ValueError("Invalid duration")

    def summarize(keys):
        def average(metric):
            values = [scores[q][metric] for q in keys if metric in scores[q]]
            return mean(values) if values else None

        spans = [error for q in keys for error in errors[q]]
        n = len(spans)
        wanted = sum(len(labels[q]["accepted_occurrences"]) for q in keys)
        found = sum(len(output[q]["ordered_hits"]) for q in keys)
        return {
            "queries": len(keys),
            "failures": sum(output[q]["status"] == "failed" for q in keys),
            "partial": sum(output[q]["status"] == "partial" for q in keys),
            "missing_channels": sum(bool(output[q].get("missing_channels")) for q in keys),
            "correct_abstention": average("correct_abstention"),
            "false_positive": average("false_positive"),
            "wrong_video": average("wrong_video"),
            "mrr": average("mrr"),
            "recall@5": average("recall@5"),
            "map_50": average("ap_50"),
            "map_50_95": average("ap_50_95"),
            "matched": n,
            "missed": wanted - n,
            "extra": found - n,
            "precision_50": n / found if found else None,
            "recall_50": n / wanted if wanted else None,
            "f1_50": 2 * n / (found + wanted) if found + wanted else None,
            "mean_iou": mean(error[2] for error in spans) if spans else None,
            "onset_ms": distribution(a for a, _, _ in spans),
            "exit_ms": distribution(b for _, b, _ in spans),
            "latency_ms": distribution(
                output[q]["elapsed_ms"] for q in keys if "elapsed_ms" in output[q]
            ),
        }

    return {
        "all": summarize(list(labels)),
        **{name: {k: summarize(v) for k, v in groups.items()} for name, groups in slices.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    print(json.dumps(report(read(args.truth), read(args.predictions)), allow_nan=False, indent=2))
