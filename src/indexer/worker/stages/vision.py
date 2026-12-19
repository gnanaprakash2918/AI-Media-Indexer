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
    check_at = guard = 0
    times = []
    pixels = []
    for elapsed, frame in frames(path, 0, duration, allowed=(0, duration)):
        if elapsed < check_at:
            continue
        check_at = (elapsed // 250 + 1) * 250
        image = frame.reformat(width=320, height=180, format="rgb24").to_ndarray()
        grid = image[::6, ::6].astype(np.int16)
        cut = prior is not None and np.abs(grid - prior).mean() > 28
        prior = grid
        if elapsed < guard and not cut:
            continue
        guard = (elapsed // 1000 + 1) * 1000
        times.append(int(elapsed))
        pixels.append(base64.b64encode(image.tobytes()).decode())
        if len(times) == 12:
            yield times, pixels
            times, pixels = [], []
    if times:
        yield times, pixels


async def encode(path, duration, check):
    results = []
    iterator = batches(path, duration)
    try:
        while batch := await asyncio.to_thread(next, iterator, None):
            times, pixels = batch
            await check()
            matrix = await rank(
                {"channel": "image", "operation": "frames", "samples": pixels}, times
            )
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
