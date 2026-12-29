"""Encode periodic, motion and scene-change frames in the source clock."""

import asyncio
import base64
from collections import deque
from itertools import batched

import numpy as np
from av.video.reformatter import VideoReformatter

from indexer.db import tables as t
from indexer.db.scope import scope, within
from indexer.media.decode import frames
from indexer.providers.local import image_space, rank
from indexer.telemetry import tracked

NORMAL_SAMPLES = 5
BURST_SAMPLES = 12
EXTRA_PER_TEN_SECONDS = 14


def local_change(delta, *, accumulated=False):
    """Require a cluster of changed grid cells, so isolated codec noise is cheap."""
    magnitude = delta.sum(axis=2, dtype=np.int16)
    # Preserve the existing distributed-motion trigger at normal cadence.
    if accumulated and np.count_nonzero(magnitude >= 144) >= 0.02 * magnitude.size:
        return True
    changed = magnitude >= 72
    count = np.count_nonzero(changed)
    if count < 4:
        return False

    def blocks(mask):
        return mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]

    if count >= 12 and np.count_nonzero(blocks(changed)) >= 6:
        return True
    # A tiny patch needs much stronger evidence across all four cells.
    return bool(np.any(blocks(magnitude >= 360)))


def novel_grid(grid, selected):
    """Compare only the bounded grids from this second, never across recordings."""
    return all(local_change(np.abs(grid - prior), accumulated=True) for prior in selected)


def samples(path, duration):
    grid_scaler = VideoReformatter()
    image_scaler = VideoReformatter()
    prior = None
    reference = None
    second = -1
    chosen: list[tuple[int, bytes, bool]] = []
    grids: list[np.ndarray] = []
    extras: deque[int] = deque()
    for elapsed, frame in frames(path, 0, duration, allowed=(0, duration), scan=True):
        ms = int(elapsed)
        grid = (
            grid_scaler.reformat(frame, width=64, height=36, format="rgb24")
            .to_ndarray()
            .astype(np.int16)
        )
        jump = np.abs(grid - prior) if prior is not None else None
        cut = jump is not None and jump.mean() > 28
        prior = grid
        if ms // 1000 != second:
            yield from chosen
            chosen = []
            grids = []
            second = ms // 1000
        elif ms == chosen[-1][0]:
            continue
        elif len(chosen) >= NORMAL_SAMPLES:
            # Reserve extra work for an abrupt, previously unseen change. Repeated
            # edits can give up a redundant tick before spending the burst budget.
            if not cut and (jump is None or jump.mean() > 8 or not local_change(jump)):
                continue
            if not novel_grid(grid, grids):
                continue
            indices = range(len(chosen) - 1, 0, -1)
            replace = next((i for i in indices if not novel_grid(grids[i], grids[:i])), None)
            while extras and extras[0] <= ms - 10_000:
                extras.popleft()
            if (
                replace is None
                and len(chosen) < BURST_SAMPLES
                and len(extras) < EXTRA_PER_TEN_SECONDS
            ):
                extras.append(ms)
            else:
                if replace is None and cut:
                    replace = next((i for i in indices if not chosen[i][2]), None)
                if replace is None:
                    continue
                chosen.pop(replace)
                grids.pop(replace)
        elif not cut:
            # An abrupt local change can appear and vanish entirely inside
            # the motion interval. Admit its onset even near a periodic tick,
            # but keep the normal cadence for camera motion and returns.
            assert reference is not None and jump is not None
            if ms - chosen[-1][0] < 180:
                if not local_change(jump):
                    continue
                if len(chosen) > 1 and (jump.mean() > 8 or not novel_grid(grid, grids)):
                    continue
            elif not local_change(np.abs(grid - reference), accumulated=True):
                continue
        reference = grid
        if frame.rotation % 90:
            raise ValueError("Unsupported frame rotation")
        turns = frame.rotation // 90
        w, h = (180, 320) if turns % 2 else (320, 180)
        image = image_scaler.reformat(frame, width=w, height=h, format="rgb24").to_ndarray()
        if turns:
            image = np.rot90(image, turns)
        # Buffer only the current second, independent of input FPS.
        chosen.append((ms, image.tobytes(), bool(cut)))
        grids.append(grid)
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
