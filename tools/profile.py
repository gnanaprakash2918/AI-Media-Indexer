"""Paired CPU and allocation probes using deterministic synthetic evidence only."""

import argparse
import asyncio
import gc
import hashlib
import json
import sys
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple
from uuid import UUID, uuid4

import numpy as np


class Caption(NamedTuple):
    id: int
    start_ms: int
    end_ms: int
    text: str


def events(count, kinds):
    return [
        {
            "video_id": "v",
            "fragment_id": f"{kind}{i}",
            "kind": kind,
            "label": "Demo",
            "confidence": 0.9,
            "start_ms": i * 3000 + offset,
            "end_ms": i * 3000 + offset + 1500,
        }
        for i in range(count)
        for kind, offset in zip(kinds, (0, 250), strict=True)
    ]


def frame_batches():
    frames = np.random.default_rng(248).standard_normal((6000, 768), dtype="<f4")
    frames /= np.linalg.norm(frames, axis=1, keepdims=True)
    return [
        (list(range(i * 200, (i + 12) * 200, 200)), frames[i : i + 12].tobytes())
        for i in range(0, len(frames), 12)
    ]


def workloads():
    from eval.temporal import measure as evaluate
    from indexer.media.boundaries import hierarchy
    from indexer.search import moments, people

    # Independent changes at the maximum sampling cadence stress hard-cut handling.
    batches = frame_batches()

    def chapters():
        return list(hierarchy(UUID(int=1), 1200000, batches, [], "fixture"))

    signals = events(3000, ("sound", "object"))
    tracks = events(1000, ("face", "voice"))
    cues = [Caption(i, i * 3000, i * 3000 + 1750, "sample") for i in range(1000)]
    person = people.Person("Demo", people.ROLES, topic="sample")
    sources = [("v", "Synthetic", 300000, cues[:100], [], [])]
    limited = [("v", "Synthetic", 300000, [], [], [])]
    page = signals[:200]
    named = tracks[:200]

    def event_page():
        return moments.combine(limited, events=page)

    def named_page():
        return moments.combine(sources, events=named, person=person)

    def isolated_events():
        return list(moments.supported([], signals, []))

    def named_windows():
        return list(people.windows(person, tracks, cues))

    def label(at):
        return {"video_id": "v", "revision_id": "r", "start_ms": at, "end_ms": at + 5000}

    cluster = [label(i * 5) for i in range(64)]
    dense_hits = cluster * 8
    sparse = [label(i * 6000) for i in range(4096)]

    def dense_evaluation():
        return evaluate(
            {"expected_action": "answer", "accepted_occurrences": cluster},
            {"ordered_hits": dense_hits},
        )

    def sparse_evaluation():
        return evaluate(
            {"expected_action": "answer", "accepted_occurrences": sparse},
            {"ordered_hits": sparse},
        )

    return (
        chapters,
        event_page,
        named_page,
        isolated_events,
        named_windows,
        dense_evaluation,
        sparse_evaluation,
    )


def fingerprint(result):
    def identifier(value):
        if not isinstance(value, UUID):
            raise TypeError("Unexpected evidence type")
        return str(value)

    data = json.dumps(result, separators=(",", ":"), allow_nan=False, default=identifier).encode()
    return hashlib.sha256(data).hexdigest(), len(data)


def measure(run, rounds):
    expected, size = fingerprint(run())
    times = []
    for _ in range(rounds):
        gc.collect()
        start = perf_counter_ns()
        result = run()
        times.append((perf_counter_ns() - start) / 1e6)
        if fingerprint(result)[0] != expected:
            raise ValueError("Output changed during timing")
        del result
    gc.collect()
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if fingerprint(result)[0] != expected:
        raise ValueError("Output changed during tracing")
    return {
        "milliseconds": times,
        "median_ms": median(times),
        "peak_python_bytes": peak,
        "output_bytes": size,
        "sha256": expected,
    }


def replay(cases, rounds):
    """Sample only this subtree. Exclude imports, setup, hashing and tracemalloc."""
    for _ in range(rounds):
        for run in cases:
            run()


def postgres(rounds):
    """Measure the actual SQL stream in one uncommitted fixture transaction."""
    from indexer.api.routes.similar import visual_batch
    from indexer.db import tables as t
    from indexer.db.session import engine, settings
    from indexer.providers.local import image_space

    if settings.profile != "fixture" or engine.url.host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Use an isolated loopback fixture database")
    tenant, library, video, revision = (uuid4() for _ in range(4))
    scope = {"tenant_id": tenant, "library_id": library}
    batches = frame_batches()
    query = np.frombuffer(batches[0][1], dtype="<f4", count=768)

    async def prepare(db):
        await db.execute(t.tenants.insert().values(id=tenant))
        await db.execute(t.libraries.insert().values(id=library, tenant_id=tenant, title="Probe"))
        await db.execute(
            t.sources.insert().values(
                **scope, id=video, title="Synthetic", kind="video", state="published"
            )
        )
        await db.execute(
            t.revisions.insert().values(
                **scope,
                id=revision,
                video_id=video,
                version=1,
                object_ref=str(revision),
                object_version="1",
                size=1,
                content_digest="0" * 64,
                duration_ms=1200000,
            )
        )
        await db.execute(
            t.frame_batches.insert(),
            [
                dict(
                    **scope,
                    revision_id=revision,
                    ordinal=i,
                    space=image_space(),
                    times_ms=times,
                    embeddings=raw,
                )
                for i, (times, raw) in enumerate(batches)
            ],
        )

    with asyncio.Runner() as runner:
        db = runner.run(engine.connect().start())
        try:
            runner.run(prepare(db))

            def score():
                rows = runner.run(visual_batch(db, scope, [revision], query))[revision]
                if len(rows) != 6000:
                    raise ValueError("Missing frame scores")
                return rows

            return measure(score, rounds)
        finally:
            runner.run(db.close())  # Roll back even on quality or timing failures.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--source", type=Path, help="Trusted checkout supplying src and eval")
    parser.add_argument("--replay", action="store_true", help="Run under a sampling profiler")
    parser.add_argument("--compare", type=Path, help="Require identical output to this JSON run")
    parser.add_argument("--postgres", action="store_true", help="Only run the local SQL probe")
    parser.add_argument("--out", type=Path, help="Write JSON as UTF-8")
    args = parser.parse_args()
    if args.rounds < 1 or (args.replay and (args.compare or args.postgres or args.out)):
        parser.error("Use positive rounds and run CPU replay separately")
    if args.source:
        root = args.source.resolve()
        for path in ("src/indexer", "eval"):
            if not (root / path / "__init__.py").is_file():
                parser.error(f"Missing {path} in the requested source")
        sys.path[:0] = [str(root / "src"), str(root)]
    if args.replay:
        replay(workloads(), args.rounds)
        return
    if args.postgres:
        results = {"visual_batch": postgres(args.rounds)}
    else:
        results = {run.__name__: measure(run, args.rounds) for run in workloads()}
    if args.compare:
        old = json.loads(args.compare.read_text(encoding="utf-8-sig"))
        if old.keys() != results.keys():
            raise ValueError("Workloads changed")
        for name, row in results.items():
            if old[name]["sha256"] != row["sha256"]:
                raise ValueError(f"Output changed for {name}")
            row["speedup"] = old[name]["median_ms"] / row["median_ms"]
    report = json.dumps(results, indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
