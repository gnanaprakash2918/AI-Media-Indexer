"""Encode periodic and scene-change frames. Keep timestamps in the source clock."""

import asyncio
import base64

import numpy as np

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.media.decode import frames
from indexer.providers.local import image_space, rank, stop


def batches(path, duration):
    prior = None
    second = -1
    changes = 0
    times = []
    pixels = []
    for elapsed, frame in frames(path, 0, duration, allowed=(0, duration)):
        # Test every decoded picture, including flashes between periodic samples.
        # Cap extra embeddings on rapidly changing footage and always keep the
        # first picture of each second. Never store the low-resolution probes.
        grid = frame.reformat(width=64, height=36, format="rgb24").to_ndarray().astype(np.int16)
        cut = prior is not None and np.abs(grid - prior).mean() > 28
        prior = grid
        if elapsed // 1000 != second:
            second = elapsed // 1000
            changes = 0
        elif cut and changes < 4:
            changes += 1
        else:
            continue
        if frame.rotation % 90:
            raise ValueError("Unsupported frame rotation")
        turns = frame.rotation // 90
        w, h = (180, 320) if turns % 2 else (320, 180)
        image = frame.reformat(width=w, height=h, format="rgb24").to_ndarray()
        if turns:
            image = np.rot90(image, turns)
        times.append(int(elapsed))
        pixels.append(base64.b64encode(image.tobytes()).decode())
        if len(times) == 12:
            yield times, pixels
            times, pixels = [], []
    if times:
        yield times, pixels


async def encode(path, duration, check):
    results = []
    previous: dict[str, np.ndarray] = {}
    iterator = batches(path, duration)
    try:
        while batch := await asyncio.to_thread(next, iterator, None):
            times, pixels = batch
            await check()
            # Only byte-identical model inputs within this job may share inference.
            # Retain one batch so static scenes spanning a boundary remain cheap.
            pending: dict[str, int] = {}
            for picture, ms in zip(pixels, times, strict=True):
                if picture not in previous:
                    pending.setdefault(picture, ms)
            if pending:
                vectors = await rank(
                    {"channel": "image", "operation": "frames", "samples": list(pending)},
                    list(pending.values()),
                )
                previous.update(zip(pending, vectors, strict=True))
            matrix = np.stack([previous[p] for p in pixels])
            previous = dict(zip(pixels, matrix, strict=True))
            results.append((times, matrix.tobytes()))
    finally:
        iterator.close()
        stop()
    if not results:
        raise ValueError("No video frames decoded")
    return results


async def save(db, job, results):
    table = t.frame_batches
    space = image_space()
    await db.execute(
        table.delete().where(within(table, job), table.c.revision_id == job.revision_id)
    )
    await db.execute(
        table.insert(),
        [
            {
                **scope(job),
                "revision_id": job.revision_id,
                "space": space,
                "ordinal": i,
                "times_ms": times,
                "embeddings": vectors,
            }
            for i, (times, vectors) in enumerate(results)
        ],
    )
