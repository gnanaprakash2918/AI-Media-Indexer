import argparse
import json
import random
from collections import defaultdict
from statistics import mean

from .score import paired, read


def compare(truth, base, candidate):
    a, b = paired(truth, base), paired(truth, candidate)
    groups = defaultdict(list)
    for row in truth:
        groups[row["source_group"]].append(row["query_id"])
    rng = random.Random(42)
    result = {}
    for metric in sorted({name for scores in a.values() for name in scores}):
        diffs = []
        for keys in groups.values():
            values = [b[k][metric] - a[k][metric] for k in keys if metric in a[k]]
            if values:
                diffs.append(mean(values))
        samples = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
        result[metric] = {
            "groups": len(diffs),
            "delta": mean(diffs),
            "interval95": [samples[50], samples[1949]],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["truth", "baseline", "candidate"]:
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    print(
        json.dumps(compare(read(args.truth), read(args.baseline), read(args.candidate)), indent=2)
    )
