"""Compare local clip models on an explicitly selected, reviewed video.

Queries arrive on stdin. The report contains only timing, ranks and synthetic control
results. No prompts, file paths, IDs or video pixels are written to the report.
"""

import argparse
import asyncio
import base64
import io
import json
import sys
import time
from contextlib import aclosing
from tempfile import SpooledTemporaryFile
from types import SimpleNamespace
from uuid import UUID

import numpy as np
from PIL import Image, ImageDraw
from sqlalchemy import select

from indexer.api.deps import LOCAL_OWNER, membership_rows, require
from indexer.api.routes.review import playback_path
from indexer.api.routes.similar import reviewed
from indexer.db import tables as t
from indexer.db.scope import latest_revision, within
from indexer.db.session import engine
from indexer.providers import clips
from indexer.search.sources import reviewed_pages, snapshot
from indexer.worker.stages.vision import save
from indexer.worker.staging import FrameStage


async def target(db, *, duration=None, video=None):
    if not clips.allowed() or engine.url.host not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError("This check requires a local library")
    principal = await db.scalar(
        select(t.principals.c.id).where(t.principals.c.subject_ref == LOCAL_OWNER)
    )
    records = []
    r, s = t.revisions.c, t.sources.c
    for lib in await membership_rows(db, principal):
        if lib.role != "reviewer":
            continue
        actor = await require("review")(
            library_id=lib.id, session=SimpleNamespace(principal_id=principal), db=db
        )
        generation = await snapshot(db, actor)
        candidates = (
            select(r.id, r.video_id)
            .join(t.sources, r.video_id == s.id)
            .where(
                latest_revision(actor),
                within(t.sources, actor),
                s.state == "published",
                r.video_id == video if video else r.duration_ms == duration,
            )
        )
        async for page in reviewed_pages(db, actor, candidates, generation):
            records.extend((actor, row.video_id, generation) for row in page)
    if len(records) != 1:
        raise ValueError("Choose one current, published and permitted video")
    user, video_id, generation = records[0]
    return user, video_id, generation, await reviewed(db, user, video_id)


def controls():
    for color, shape in (
        ("red", "ellipse"),
        ("blue", "rectangle"),
        ("green", "ellipse"),
        ("yellow", "rectangle"),
    ):
        im = Image.new("RGB", (384, 256), "white")
        getattr(ImageDraw.Draw(im), shape)((100, 36, 284, 220), fill=color)
        out = io.BytesIO()
        im.save(out, "JPEG")
        yield (
            "a "
            + color
            + (" circle" if shape == "ellipse" else " square")
            + " on a white background",
            [base64.b64encode(out.getvalue()).decode()] * 4,
        )


async def smoke(model):
    prompts, samples = zip(*controls(), strict=True)
    labels = clips.vectors(await model.predict({"queries": prompts}), 4)
    matrix = np.vstack(
        [
            clips.vectors(await model.predict({"clips": samples[i : i + 2]}), 2)
            for i in range(0, 4, 2)
        ]
    )
    scores = labels @ matrix.T
    return int((scores.argmax(1) == np.arange(4)).sum())


def report(stage, query, reference, foil):
    hits = []
    for ticks, raw in stage:
        scores = np.frombuffer(raw, dtype="<f4").reshape(-1, 768) @ query
        hits.extend(zip(ticks, scores.tolist(), strict=True))
    hits.sort(key=lambda entry: -entry[1])
    result = {"best_start_ms": hits[0][0], "score": round(hits[0][1], 5)}
    for name, ms in (("expected", reference), ("unrelated", foil)):
        if ms is not None:
            result[name + "_rank"] = next(
                i + 1 for i, (at, _) in enumerate(hits) if at <= ms < at + clips.WINDOW
            )
    return result


async def run(args, queries):
    async with engine.begin() as db:
        user, video, generation, media = await target(
            db, duration=args.duration_ms, video=args.video
        )

    async def validate(db):
        current, _, active, source = await target(db, video=video)
        if user != current or generation != active or source != media:
            raise RuntimeError("Library changed, discard the benchmark")

    async def check():
        async with engine.begin() as db:
            await validate(db)

    if any(
        ms is not None and not 0 <= ms < media.duration_ms
        for ms in [args.expected_ms, args.unrelated_ms]
    ):
        raise ValueError("Expected times must be in the video")
    async with aclosing(clips.Encoder(args.model)) as model:
        print("synthetic top-1 / 4", await smoke(model), flush=True)
        with SpooledTemporaryFile(max_size=4 << 20) as scratch, playback_path(media) as path:
            stage = FrameStage(scratch)
            start = time.monotonic()
            await clips.encode(args.model, path, media.duration_ms, check, stage, encoder=model)
            elapsed = round(time.monotonic() - start, 2)
            results = []
            for i, query in enumerate(queries):
                vector = clips.vectors(await model.predict({"queries": [query]}), 1)[0]
                results.append(
                    report(
                        stage,
                        vector,
                        args.expected_ms if i == 0 else None,
                        args.unrelated_ms if i == 0 else None,
                    )
                )
            async with engine.begin() as db:
                await validate(db)
                if args.publish:
                    await save(
                        db,
                        user,
                        stage,
                        space=clips.space(args.model),
                        revision_id=media.revision_id,
                    )
            print(
                json.dumps(
                    {
                        "model": args.model,
                        "windows": stage.count,
                        "seconds": elapsed,
                        "published": args.publish,
                        "results": results,
                    }
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("gemma", "qwen"))
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--duration-ms", type=int)
    target.add_argument("--video", type=UUID)
    parser.add_argument("--expected-ms", type=int, help="Known positive for the first query")
    parser.add_argument("--unrelated-ms", type=int, help="Known negative for the first query")
    parser.add_argument(
        "--publish", action="store_true", help="Store only this model's clip vectors"
    )
    parser.add_argument("--index-only", action="store_true", help="Skip stdin")
    args = parser.parse_args()
    queries = [] if args.index_only else [q.strip() for q in sys.stdin if q.strip()]
    if len(queries) > 16 or any(len(q) > 420 for q in queries):
        parser.error("Provide at most 16 short queries")
    asyncio.run(run(args, queries))


if __name__ == "__main__":
    main()
