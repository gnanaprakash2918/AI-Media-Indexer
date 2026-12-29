"""Build anonymous groups within one permitted track session. Discard model inputs."""

import asyncio
import json
import logging
from itertools import pairwise
from uuid import uuid4

from indexer.db import tables as t
from indexer.db.scope import scope
from indexer.db.session import settings
from indexer.policy.tracks import PYTHON, installed, voice_method
from indexer.telemetry import emit, tracked

LONG_FACE_MS = 3000


def available(kind):
    return installed("face_comparison" if kind == "face" else "voice")


def face_examples(items):
    """Prefer clear observations from distinct moments in the current group."""
    candidates = []
    limit = 3
    for item in items:
        detections = sorted(item["detections"], key=lambda d: d["pts"])
        # Keep the same temporal coverage during ingestion and later regrouping.
        # Distribute extra samples like PostgreSQL ntile, earliest buckets first.
        parts = 5 if item["end_ms"] - item["start_ms"] >= LONG_FACE_MS else 3
        limit = max(limit, parts)
        size, extra = divmod(len(detections), parts)
        cuts = [i * size + min(i, extra) for i in range(parts + 1)]
        best = [max(detections[a:b], key=lambda d: d["score"]) for a, b in pairwise(cuts) if b > a]
        for rank, detection in enumerate(sorted(best, key=lambda d: -d["score"])):
            box = detection["box"]
            num, den = box["tb"]
            at = detection["pts"] * num * 1000 // den
            # Older fragments rounded the first observation. Keep that
            # measured crop available on a reviewed regroup.
            first = item["start_ms"]
            legacy_first = at + 1 == first and round(detection["pts"] * num * 1000 / den) == first
            if (first <= at or legacy_first) and at < item["end_ms"]:
                candidates.append((rank, -detection["score"], at, box))
    # When revisiting a large group, sample across its entire history.
    # Neighboring high-confidence views may all have the same lighting or pose.
    top = sorted((c for c in candidates if c[0] == 0), key=lambda r: r[2])
    if len(top) >= 5:
        limit = 5
    preferred = []
    if len(top) > limit:
        for part in range(limit):
            section = top[part * len(top) // limit : (part + 1) * len(top) // limit]
            preferred.append(min(section, key=lambda r: r[1]))
    examples: list[dict] = []
    for _, _, at, box in sorted(preferred, key=lambda r: r[:3]) + sorted(
        candidates, key=lambda r: r[:3]
    ):
        if all(abs(at - other["start_ms"]) >= 180 for other in examples):
            examples.append({"start_ms": at, "end_ms": at + 1, "box": box})
            if len(examples) == limit:
                break
    return examples


def samples(kind, rows):
    """One comparison per group, with all its intervals for collision checks."""
    minimum = 800 if kind == "voice" and voice_method() != "eres2net" else 1000
    by_key: dict = {}
    for row in rows:
        by_key.setdefault(row["key"], []).append(row)
    keys, values = [], []
    for key, items in by_key.items():
        if any(item["uncertain"] or item.get("overlap") for item in items):
            continue
        spans = sorted((item["start_ms"], item["end_ms"]) for item in items)
        if any(b > c for (_, b), (c, _) in pairwise(spans)):
            continue
        if kind == "voice":
            start, end = max(spans, key=lambda span: span[1] - span[0])
            if end - start < minimum:
                continue
            sample = {"start_ms": start, "end_ms": end, "box": None}
        else:
            examples = face_examples(items)
            if not examples:
                continue
            sample = {**examples[0], "examples": examples}
            if "prior" in items[0]:
                sample["prior"] = items[0]["prior"]
        keys.append(key)
        values.append({**sample, "spans": spans})
    return keys, values


def assignments(groups, keys, inputs=None):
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
        if inputs is not None:
            spans = sorted(span for i in group for span in inputs[i]["spans"])
            if any(end > start for (_, end), (start, _) in pairwise(spans)):
                raise ValueError("Proposed group has overlapping tracks")
    return [[keys[i] for i in group] for group in groups]


def face_report(data, keys):
    if (
        not isinstance(data, dict)
        or data.get("model")
        not in (
            "ArcFace",
            "ArcFace + HDBSCAN",
            "ArcFace + average linkage",
            "ArcFace + gallery",
            "EdgeFace Base",
            "SFace",
            "SFace + DBSCAN",
            "SFace + DBSCAN + EdgeFace Base",
        )
        or "groups" not in data
        or not isinstance(indices := data.get("usable"), list)
        or len(indices) > len(keys)
        or any(type(i) is not int or not 0 <= i < len(keys) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Invalid face report")
    return data["groups"], {keys[i] for i in indices}, data["model"]


class ComparisonUnavailable(Exception):
    def __init__(self, reason="unavailable", *, exit_code=None):
        super().__init__(reason)
        self.reason = reason
        self.exit_code = exit_code


def face_method():
    if (
        settings.face_grouping == "query-decompose"
        and installed("buffalo_l")
        and installed("edgeface")
        and installed("face_comparison")
    ):
        return "face_query_decompose"
    if settings.face_grouping != "main" and installed("edgeface"):
        return "face_dbscan_edge"
    return "face_dbscan"


@tracked
async def compare(kind, path, rows, check, *, report=None):
    keys, inputs = samples(kind, rows)
    if len(inputs) < 2:
        return []
    if len(inputs) > 50000:
        raise ComparisonUnavailable("capacity")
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
            *(["--report"] if report is not None else []),
            *(["--wespeaker"] if kind == "voice" and voice_method() != "eres2net" else []),
            *(["--corroborate"] if kind == "voice" and voice_method() == "hybrid" else []),
            *(
                ["--query-decompose"]
                if kind == "face" and face_method() == "face_query_decompose"
                else []
            ),
            *(["--main-only"] if kind == "face" and face_method() == "face_dbscan" else []),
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
    except TimeoutError as exc:
        raise ComparisonUnavailable("timeout") from exc
    except OSError as exc:
        raise ComparisonUnavailable("process") from exc
    finally:
        if proc.returncode is None:
            proc.kill()
            await task
    await check()
    if proc.returncode:
        raise ComparisonUnavailable("process", exit_code=abs(proc.returncode))
    try:
        data = json.loads(output)
        if report is not None:
            raw = data
            data, usable, model = face_report(raw, keys)
            compared, primary = raw.get("compared", len(usable)), raw.get("primary", 0)
            if type(compared) is not int or not len(usable) <= compared <= len(keys):
                raise ValueError("Invalid face comparison count")
            if type(primary) is not int or not 0 <= primary <= compared // 2:
                raise ValueError("Invalid initial group count")
            report.update(usable=usable, model=model, compared=compared, primary=primary)
        groups = assignments(data, keys, inputs)
        if report is not None and any(key not in usable for group in groups for key in group):
            raise ValueError("Unmeasured group member")
    except ValueError as exc:
        raise ComparisonUnavailable("invalid") from exc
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
            revision = row.get("revision", 0)
            yield dict(
                **scope(user),
                target_ref=row["id"],
                actor=row["session_id"],
                expected_revision=revision,
                new_revision=revision + 1,
                supersedes=row.get("parent"),
                action="label_track",
                reason_code="automatic",
                idempotency_key=f"automatic/{row['id']}/{revision}",
                patch={"group": group_id, "original": row["label"], "label": row["label"]},
            )


async def persist(db, user, tracks, groups):
    from itertools import batched

    for chunk in batched(corrections(user, tracks, groups), 500):
        await db.execute(t.corrections.insert(), list(chunk))


def unavailable(kind, failure=None):
    emit(
        "grouping.unavailable",
        logging.WARNING,
        stage=kind,
        reason=failure.reason if failure else "unavailable",
        exit_code=failure.exit_code if failure else None,
    )
