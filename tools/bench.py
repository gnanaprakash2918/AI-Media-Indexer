"""Report scheduling overhead separately from real media throughput."""

import argparse
import json
import tracemalloc
from time import perf_counter

from indexer.db.session import settings
from indexer.media.sampler import guards
from indexer.media.windows import cores
from tools.models import check


def schedule(hours):
    duration = round(hours * 3600000)
    if duration < 1:
        raise ValueError
    tracemalloc.start()
    start = perf_counter()
    count = sum(1 for _ in cores(duration))
    samples = sum(1 for _ in guards(duration))
    seconds = perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "work": "clock scheduling only",
        "hours": hours,
        "cores": count,
        "guards": samples,
        "seconds": seconds,
        "peak_python_bytes": peak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", nargs="+", type=float, required=True)
    parser.add_argument("--profile", choices=["fixture", "base", "plus", "live"], required=True)
    args = parser.parse_args()
    for hours in args.hours:
        print(json.dumps(schedule(hours)))
    if args.profile != "fixture":
        check(args.profile)
        if settings.profile != args.profile:
            raise SystemExit("Missing active benchmark profile")
        raise SystemExit("A measured media replay is required")
