"""Measure what the local action verifier can actually see on generated controls."""

import argparse
import asyncio
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import av
import numpy as np
from PIL import Image, ImageDraw

from indexer.api.routes.agent import inputs, visual_candidates
from indexer.api.routes.similar import explained_frames, frame_candidates
from indexer.db.session import settings
from indexer.media.boundaries import hierarchy
from indexer.providers import grounding, local
from indexer.providers.prompts import motion_v1, motion_v2
from indexer.search import explain
from indexer.search.agent import evaluate_action
from indexer.search.hybrid import review_index
from indexer.search.moments import combine, visual_breaks
from indexer.search.timeline import project
from indexer.storage.base import new_key
from indexer.storage.local import Local
from indexer.worker.stages import vision

DURATION = 4000
PROMPTS = {"ball": "a red ball moves from left to right", "square": "a blue square moves upward"}


def draw(path, subject, first, length, direction):
    """One uninterrupted camera view. Positive direction follows the query for this control."""
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("mpeg4", rate=25)
        stream.cctx.width, stream.cctx.height = 640, 360
        stream.cctx.pix_fmt = "yuv420p"
        for i in range(DURATION // 40):
            image = Image.new("RGB", (640, 360), "#edece5")
            pen = ImageDraw.Draw(image)
            pen.rectangle((0, 232, 640, 360), fill="#98b1bb")
            if first <= i < first + length:
                shift = direction * ((i - first) / (length - 1) - 0.5)
                if subject == "square":
                    y = 180 - round(shift * 200)
                    pen.rectangle((256, y - 44, 344, y + 44), fill="#1542e0")
                else:
                    x = 320 + round(shift * 340)
                    pen.ellipse((x - 52, 128, x + 52, 232), fill="#dc2020")
            out.mux(stream.encode(av.VideoFrame.from_image(image)))
        out.mux(stream.encode())


def position(image, subject):
    with Image.open(io.BytesIO(base64.b64decode(image))) as picture:
        r, g, b = np.asarray(picture).transpose(2, 0, 1)
        if subject == "square":
            ys = np.nonzero((r < 100) & (g < 110) & (b > 155))[0]
            return picture.height - 1 - int(np.median(ys)) if len(ys) > 100 else None
        xs = np.nonzero((r > 150) & (g < 90) & (b < 90))[1]
        return int(np.median(xs)) if len(xs) > 100 else None


def travel(xs):
    """Score strict progress in the requested direction along the measured axis."""
    if len(xs) != 3 or None in xs:
        return 0
    a, b, c = xs
    if min(b - a, c - b) > 5:
        return 1
    if min(a - b, b - c) > 5:
        return -1
    return 0


async def replay(storage, subject, question, first, length, direction):
    async def check():
        return None

    key = new_key("derived")
    path = storage.path(key)
    path.parent.mkdir(exist_ok=True)
    draw(path, subject, first, length, direction)
    size, version = storage.stat(key)
    video = uuid5(NAMESPACE_URL, f"motion/{subject}/{first}/{length}/{direction}")
    source = SimpleNamespace(
        object_ref=key, mime="video/mp4", size=size, version=version, duration_ms=DURATION
    )
    cuts = set()
    batches = await vision.encode(path, DURATION, check, cuts)
    parts = [
        SimpleNamespace(**p)
        for p in hierarchy(video, DURATION, batches, [], local.image_space(), cuts)
    ]
    frames = [
        (ms, float(score))
        for times, raw in batches
        for ms, score in zip(times, local.unpack(raw, len(times)) @ question, strict=True)
    ]
    frames.sort(key=lambda pair: -pair[1])
    sources = [(video, "Generated", DURATION, [], frames, [])]
    # Compare automatic boundaries and the same camera shot after a reviewer merge.
    merged = {p.id: [] for p in parts if p.level == "chapter"}
    for segmentation, edits in (("auto", {}), ("merged", merged)):
        timeline = project(parts, edits)
        edges = visual_breaks(frames, timeline)
        ranked = combine(sources, divisions={video: edges}, limit=None)
        for hit in ranked:
            hit["explanation"] = explain.combined(hit)
        raw = list(frame_candidates(video, "Generated", DURATION, frames, edges=edges))
        result = {
            "items": ranked,
            "visual": {"items": explained_frames(raw)},
            "_review": review_index(sources, {video: timeline}),
        }
        row = {
            "subject": subject,
            "segmentation": segmentation,
            "length_ms": length * 40,
            "direction": direction,
            "first_ms": first * 40,
            "events": len(timeline.scenes),
        }
        for label, adaptive in (("fixed", False), ("adaptive", True)):
            hits = visual_candidates(result, motion=adaptive)
            entries = await inputs(hits[:1], {video: source}, set(), motion=True)
            xs = [position(image, subject) for entry in entries for image in entry["images"]]
            row[label] = {
                "views": xs,
                "travel": travel(xs),
                "entries": entries,
                "at": hits[0]["frame_ms"] if hits else None,
            }
        if row["fixed"]["at"] != row["adaptive"]["at"]:
            raise ValueError("The original top result changed")
        yield row


async def run(subject, verify=False):
    query = PROMPTS[subject]
    if (
        settings.object_backend != "local"
        or not local.enabled()
        or (verify and not grounding.available())
    ):
        raise SystemExit("Enable local retrieval and install the requested models first.")
    cases = [(27, 13, 1), (38, 16, 1), (41, 20, 1), (10, 70, 1), (27, 16, 0), (27, 16, -1)]
    if subject == "square":
        cases = [(12, 18, 1), (34, 30, 1), (44, 23, 0), (15, 30, -1)]
    original = settings.media_root
    rows = []
    try:
        question = (
            await local.rank(
                {"channel": "image", "operation": "questions", "queries": [query], "retain": True},
                [0],
            )
        )[0]
        with TemporaryDirectory() as folder:
            settings.media_root = Path(folder)
            storage = Local(settings.media_root)
            for case in cases:
                async for row in replay(storage, subject, question, *case):
                    rows.append(row)
    finally:
        settings.media_root = original
        await local.shutdown()

    model = grounding.Grounder() if verify else None
    try:
        for row in rows:
            for key in ("fixed", "adaptive"):
                result = row[key]
                entries = result.pop("entries")
                if model:
                    try:
                        prompt = motion_v1 if key == "fixed" else motion_v2
                        result["accepted"] = bool(
                            await evaluate_action(model, query, entries, set(), prompts=prompt)
                        )
                    except ValueError:
                        result["invalid_verdict"] = True
                        result["accepted"] = False
            print(json.dumps(row), flush=True)
        for segmentation in ("auto", "merged"):
            group = [row for row in rows if row["segmentation"] == segmentation]
            expected = [r for r in group if r["direction"] == 1]
            wrong = [r for r in group if r["direction"] != 1]
            for label in ("fixed", "adaptive"):
                totals = {
                    "subject": subject,
                    "segmentation": segmentation,
                    "method": label,
                    "positive_controls": len(expected),
                    "negative_controls": len(wrong),
                    "visible_motion": sum(r[label]["travel"] == 1 for r in expected),
                    "wrong_motion": sum(r[label]["travel"] == 1 for r in wrong),
                }
                if model:
                    totals["invalid_verdicts"] = sum(
                        bool(r[label].get("invalid_verdict")) for r in group
                    )
                    totals["accepted_positive"] = sum(r[label]["accepted"] for r in expected)
                    totals["accepted_negative"] = sum(r[label]["accepted"] for r in wrong)
                print(json.dumps(totals))
    finally:
        if model:
            await model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run the local visual verifier too.")
    parser.add_argument("--subject", choices=tuple(PROMPTS), default="ball")
    args = parser.parse_args()
    asyncio.run(run(args.subject, args.verify))
