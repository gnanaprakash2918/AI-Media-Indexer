"""Build anonymous groups within one permitted track session. Discard model inputs."""

import asyncio
import json
import logging
from uuid import uuid4

from indexer.api.deps import scope
from indexer.db import tables as t
from indexer.policy.tracks import PYTHON, installed
from indexer.telemetry import emit, tracked


def available(kind):
    return installed("face_comparison" if kind == "face" else "voice")


def samples(kind, rows):
    """One measured face or isolated turn per track, with all intervals for exclusion."""
    by_key: dict = {}
    for row in rows:
        by_key.setdefault(row["key"], []).append(row)
    keys, values = [], []
    for key, items in by_key.items():
        if any(item["uncertain"] or item.get("overlap") for item in items):
            continue
        spans = sorted((item["start_ms"], item["end_ms"]) for item in items)
        if kind == "voice":
            start, end = max(spans, key=lambda span: span[1] - span[0])
            if end - start < 1000:
                continue
            box = None
        else:
            best = max(
                (d for row in items for d in row["detections"]),
                key=lambda d: d["score"],
                default=None,
            )
            if not best:
                continue
            box = best["box"]
            num, den = box["tb"]
            start = round(best["pts"] * num * 1000 / den)
            if not any(a <= start < b for a, b in spans):
                continue
            end = start + 1
        keys.append(key)
        values.append({"start_ms": start, "end_ms": end, "box": box, "spans": spans})
    return keys, values


def assignments(groups, keys):
    seen: set[int] = set()
    if not isinstance(groups, list) or len(groups) > len(keys) // 2:
        raise ValueError("Invalid group result")
    for group in groups:
        if not isinstance(group, list) or not 2 <= len(group) <= 1000:
            raise ValueError("Invalid group")
        for index in group:
            if type(index) is not int or not 0 <= index < len(keys) or index in seen:
                raise ValueError("Invalid group member")
            seen.add(index)
    return [[keys[i] for i in group] for group in groups]


class ComparisonUnavailable(Exception):
    pass


@tracked
async def compare(kind, path, rows, check):
    keys, inputs = samples(kind, rows)
    if len(inputs) < 2:
        return []
    if not available(kind):
        raise ComparisonUnavailable
    await check()
    emit("grouping.started", stage=kind, candidates=len(inputs))
    try:
        proc = await asyncio.create_subprocess_exec(
            str(PYTHON.resolve()),
            "-m",
            "tools.track_compare",
            kind,
            str(path),
            "automatic",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError as exc:
        raise ComparisonUnavailable from exc
    task = asyncio.create_task(proc.communicate(json.dumps(inputs).encode()))
    try:
        async with asyncio.timeout(900):
            while not task.done():
                if not (await asyncio.wait([task], timeout=2))[0]:
                    await check()
            output, _ = task.result()
    except (TimeoutError, OSError) as exc:
        raise ComparisonUnavailable from exc
    finally:
        if proc.returncode is None:
            proc.kill()
            await task
    await check()
    if proc.returncode:
        raise ComparisonUnavailable
    try:
        groups = assignments(json.loads(output), keys)
    except ValueError as exc:
        raise ComparisonUnavailable from exc
    emit(
        "grouping.complete",
        stage=kind,
        candidates=len(inputs),
        results=len(groups),
        count=sum(map(len, groups)),
    )
    return groups


def corrections(user, tracks, groups):
    """An estimated link has a producer job as actor. Only a user edit can add a name."""
    for group in groups:
        group_id = str(uuid4())
        for key in group:
            row = tracks[key]
            yield dict(
                **scope(user),
                target_ref=row["id"],
                actor=row["session_id"],
                expected_revision=0,
                new_revision=1,
                action="label_track",
                reason_code="automatic",
                idempotency_key=f"automatic/{row['id']}",
                patch={"group": group_id, "original": row["label"], "label": row["label"]},
            )


async def persist(db, user, tracks, groups):
    from itertools import batched

    for chunk in batched(corrections(user, tracks, groups), 500):
        await db.execute(t.corrections.insert(), list(chunk))


def unavailable(kind):
    emit("grouping.unavailable", logging.WARNING, stage=kind)
