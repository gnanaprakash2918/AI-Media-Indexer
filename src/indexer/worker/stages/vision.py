"""Encode periodic, motion and scene-change frames in the source clock."""

import asyncio
import base64
from itertools import batched

import numpy as np
from av.video.reformatter import VideoReformatter

from indexer.db import tables as t
from indexer.db.scope import scope, within
from indexer.media.decode import frames
from indexer.providers.local import image_space, rank
from indexer.telemetry import tracked


def samples(path, duration):
    grid_scaler = VideoReformatter()
    image_scaler = VideoReformatter()
    prior = None
    reference = None
    second = -1
    chosen: list[tuple[int, bytes, bool]] = []
    for elapsed, frame in frames(path, 0, duration, allowed=(0, duration), scan=True):
        ms = int(elapsed)
        grid = (
            grid_scaler.reformat(frame, width=64, height=36, format="rgb24")
            .to_ndarray()
            .astype(np.int16)
        )
        cut = prior is not None and np.abs(grid - prior).mean() > 28
        prior = grid
        if ms // 1000 != second:
            yield from chosen
            chosen = []
            second = ms // 1000
        elif cut:
            # Preserve the periodic frame and prioritize cuts over nearby motion.
            if len(chosen) == 5:
                replace = next((i for i in range(4, 0, -1) if not chosen[i][2]), None)
                if replace is None:
                    continue
                chosen.pop(replace)
        else:
            if len(chosen) == 5 or ms - chosen[-1][0] < 180:
                continue
            # Local motion can be too small to trigger a full-frame cut. Compare
            # to the last retained image to capture accumulated movement.
            assert reference is not None
            delta = np.abs(grid - reference).sum(axis=2)
            if np.count_nonzero(delta >= 144) < 0.02 * delta.size:
                continue
        reference = grid
        if frame.rotation % 90:
            raise ValueError("Unsupported frame rotation")
        turns = frame.rotation // 90
        w, h = (180, 320) if turns % 2 else (320, 180)
        image = image_scaler.reformat(frame, width=w, height=h, format="rgb24").to_ndarray()
        if turns:
            image = np.rot90(image, turns)
        # Retain at most five downscaled images, independent of input FPS.
        chosen.append((ms, image.tobytes(), bool(cut)))
    yield from chosen


def batches(path, duration, cuts=None):
    times = []
    pixels = []
    for ms, image, cut in samples(path, duration):
        if cut and cuts is not None:
            cuts.add(ms)
        times.append(ms)
        pixels.append(base64.b64encode(image).decode())
        if len(times) == 12:
            yield times, pixels
            times, pixels = [], []
    if times:
        yield times, pixels


@tracked
async def encode(path, duration, check, cuts=None, *, sink=None):
    from indexer.worker.progress import measure

    results = [] if sink is None else sink
    encoded = 0
    previous: dict[str, np.ndarray] = {}
    iterator = batches(path, duration, cuts)
    # While the current images are with the encoder, decode at most one
    # additional batch. Only one thread advances the generator at a time.
    pending_decode = asyncio.create_task(asyncio.to_thread(next, iterator, None))
    try:
        while batch := await asyncio.shield(pending_decode):
            times, pixels = batch
            await check()
            pending_decode = asyncio.create_task(asyncio.to_thread(next, iterator, None))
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
            encoded += len(times)
            measure("frames", encoded, times[-1], duration)
    finally:
        # Cancelling a thread future does not stop FFmpeg. Drain it before
        # closing the iterator and preserve the original failure.
        await asyncio.gather(pending_decode, return_exceptions=True)
        iterator.close()
    if not results:
        raise ValueError("No video frames decoded")
    return results


@tracked
async def save(db, job, results, *, space=None, revision_id=None):
    table = t.frame_batches
    space = space or image_space()
    revision_id = revision_id or job.revision_id
    await db.execute(
        table.delete().where(
            within(table, job), table.c.revision_id == revision_id, table.c.space == space
        )
    )
    for batch in batched(enumerate(results), 128):
        await db.execute(
            table.insert(),
            [
                {
                    **scope(job),
                    "revision_id": revision_id,
                    "space": space,
                    "ordinal": i,
                    "times_ms": times,
                    "embeddings": vectors,
                }
                for i, (times, vectors) in batch
            ],
        )
