"""Paired review-slot experiment on generated recordings, with no catalog access."""

import asyncio
import base64
import json
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from indexer.api.routes.agent import visual_candidates
from indexer.api.routes.similar import explained_frames, frame_candidates
from indexer.db.session import settings
from indexer.media.boundaries import hierarchy
from indexer.providers import local
from indexer.search import explain
from indexer.search.hybrid import review_index
from indexer.search.moments import combine, visual_breaks
from indexer.search.timeline import project
from indexer.worker.stages import vision
from tools.clip_bench import controls


def measure(ticks, spans):
    """An indexed tick can cover its own occurrence once. Preview padding gets no credit."""

    first = bool(ticks and any(a <= ticks[0] < b for a, b in spans))
    # Match each unique tick to the earliest-ending available interval.
    # This leaves later-ending spans available for later observations.
    remaining = sorted(spans, key=lambda span: span[1])
    for at in sorted(set(ticks)):
        for i, (a, b) in enumerate(remaining):
            if a <= at < b:
                remaining.pop(i)
                break
    return first, len(spans) - len(remaining)


def candidates(video, duration, frames, timeline, *, review=True, depth=None):
    sources = [(video, "Control", duration, [], frames, [])]
    # The ablation uses the same measured scores with fixed spacing alone.
    edges = visual_breaks(frames, timeline) if timeline is not None else []
    ranked = combine(sources, divisions={video: edges}, limit=None)
    if not review:
        width = settings.visual_review_budget if depth is None else depth
        return [hit["matches"]["frame"]["at"] for hit in ranked[:width]]
    for hit in ranked:
        hit["explanation"] = explain.combined(hit)
    raw = list(frame_candidates(video, "Control", duration, frames, edges=edges))
    result = {"items": ranked, "visual": {"items": explained_frames(raw)}}
    if timeline is not None:
        result["_review"] = review_index(sources, {video: timeline})
    hits = visual_candidates(result)
    return [h["frame_ms"] for h in hits[: settings.visual_review_budget]]


def write_control(path, samples, sequence):
    """Render a sequence of subjects at known presentation times."""
    ticks_per_second = 5
    truth: list[list[tuple[int, int]]] = [[] for _ in samples]
    payload = bytearray()
    elapsed = 0
    for i, length in sequence:
        end = elapsed + length * 1000 // ticks_per_second
        truth[i].append((elapsed, end))
        payload.extend(samples[i] * length)
        elapsed = end
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-framerate",
            str(ticks_per_second),
            "-vcodec",
            "mjpeg",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=payload,
        check=True,
    )
    return elapsed, truth


async def run():
    async def check():
        # Only the generated test pattern in this private temporary directory is read.
        return None

    prompts, images = zip(*controls(), strict=True)
    samples = [base64.b64decode(group[0]) for group in images]
    queries = await local.rank(
        {"channel": "image", "operation": "questions", "queries": prompts, "retain": True},
        range(len(prompts)),
    )
    report = {"encoder": local.image_space(), "budget": settings.visual_review_budget, "cases": {}}
    cycles = {"single": [25], "rapid": [3, 3, 3], "long": [60, 60, 60], "mixed": [25, 3, 60]}
    cases = {
        name: [(i, length) for length in lengths for i in range(len(samples))]
        for name, lengths in cycles.items()
    }
    # A separate stress case changes both order and dwell time and has
    # more true appearances than the default number of review slots.
    rng = np.random.default_rng(42)
    variable = []
    while len(variable) < len(samples) * 4:
        order = rng.permutation(len(samples))
        if variable and order[0] == variable[-1][0]:
            continue
        variable.extend((int(i), int(rng.integers(2, 60))) for i in order)
    cases["variable"] = variable
    with TemporaryDirectory() as root:
        for name, sequence in cases.items():
            video = uuid5(NAMESPACE_URL, f"synthetic/controls/{name}")
            path = Path(root) / (name + ".mp4")
            duration, truth = write_control(path, samples, sequence)
            cuts = set()
            batches = await vision.encode(path, duration, check, cuts)
            parts = hierarchy(video, duration, batches, [], local.image_space(), cuts)
            timeline = project((SimpleNamespace(**item) for item in parts), {})
            times = [tick for ticks, _ in batches for tick in ticks]
            matrix = np.vstack([local.unpack(raw, len(ticks)) for ticks, raw in batches])
            scores = (queries @ matrix.T).tolist()
            result = {
                "duration_ms": duration,
                "frames": len(times),
                "events": len(timeline.scenes),
                "occurrences": sum(map(len, truth)),
                "queries": len(prompts),
            }
            leaders = []
            for method, outline in (("prior", None), ("fast", timeline), ("hybrid", timeline)):
                review = method == "hybrid"
                elapsed = []
                first_ticks = []
                correct = found = 0
                expanded = {4: 0, 10: 0}
                for values, spans in zip(scores, truth, strict=True):
                    frames = sorted(zip(times, values, strict=True), key=lambda pair: -pair[1])
                    ticks = candidates(video, duration, frames, outline, review=review)
                    first_ticks.append(ticks[:1])
                    first, distinct = measure(ticks, spans)
                    correct += first
                    found += distinct
                    if method == "fast":
                        # Measure deeper results from the same scored samples.
                        # Do not increase the optional verifier's call budget.
                        more = candidates(video, duration, frames, outline, review=False, depth=10)
                        for depth in expanded:
                            expanded[depth] += measure(more[:depth], spans)[1]
                    for _ in range(10):
                        start = perf_counter()
                        replay = candidates(video, duration, frames, outline, review=review)
                        elapsed.append((perf_counter() - start) * 1000)
                        if replay != ticks:
                            raise RuntimeError("Non-repeatable selection")
                result[method] = {
                    "correct_first": correct,
                    "distinct_found": found,
                    "median_selection_ms": round(median(elapsed), 3),
                }
                if method == "fast":
                    result[method]["distinct_by_depth"] = expanded
                leaders.append(first_ticks)
            result["identical_leaders"] = leaders[0] == leaders[1] == leaders[2]
            report["cases"][name] = result
    return report


async def main():
    try:
        print(json.dumps(await run(), indent=2))
    finally:
        owner = local._process
        local.stop()
        if owner is not None:
            await owner.communicate()


if __name__ == "__main__":
    asyncio.run(main())
