import asyncio
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from sqlalchemy import select

from indexer.api.deps import scope, within
from indexer.db import tables as t
from indexer.db.session import engine
from indexer.media.probe import probe
from indexer.media.subtitles import parse
from indexer.policy.decide import decide
from indexer.storage import store

from ..scheduler import commit, digest, event


def prepare(rev, side):
    backend = store()
    with TemporaryDirectory() as scratch:
        path = Path(scratch) / "input.mp4"
        checksum = hashlib.sha256()
        with path.open("xb") as out:
            for offset in range(0, rev.size, 1024**2):
                chunk = backend.read_range(
                    rev.object_ref, offset, min(rev.size, offset + 1024**2), rev.object_version
                )
                checksum.update(chunk)
                out.write(chunk)
        if checksum.hexdigest() != rev.content_digest:
            raise ValueError("Changed media")
        info = probe(path)
        if info["duration_ms"] != rev.duration_ms:
            raise ValueError("Review duration mismatch")
        data = backend.read_range(side.object_ref, 0, side.size, backend.stat(side.object_ref)[1])
        if hashlib.sha256(data).hexdigest() != side.expected_digest:
            raise ValueError("Changed subtitle")
        cues = list(parse(data.decode("utf-8-sig")))
        if not cues or any(end > rev.duration_ms for _, end, _ in cues):
            raise ValueError("Invalid source time")
        target = Path(scratch) / "preview.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c:v",
                "copy",
                "-an",
                "-movflags",
                "+faststart",
                str(target),
            ],
            timeout=30,
            check=True,
        )
        with target.open("rb") as stream:
            key = backend.promote(backend.put_staged(stream))
        size, version = backend.stat(key)
        return (
            info,
            cues,
            {"object_ref": key, "size": size, "version": version, "mime": "video/mp4"},
        )


def span(start, end):
    return {
        "start_ms": start,
        "end_ms": end,
        "start_pts": start,
        "end_pts": end,
        "continuity_id": "0",
    }


async def index(job):
    async with engine.begin() as db:
        if not await decide(db, job, job.revision_id, "process", None, job.epoch):
            raise ValueError("Missing review")
        rev = (
            await db.execute(
                select(t.revisions).where(
                    within(t.revisions, job), t.revisions.c.id == job.revision_id
                )
            )
        ).one()
        side = (
            await db.execute(
                select(t.uploads).where(
                    within(t.uploads, job),
                    t.uploads.c.revision_id == rev.id,
                    t.uploads.c.kind == "subtitle",
                )
            )
        ).one()
    info, cues, rendition = await asyncio.to_thread(prepare, rev, side)

    async def publish(db, job, rows):
        source = dict(**scope(job), revision_id=rev.id)
        await db.execute(t.renditions.insert().values(**source, **rendition))
        for stream in info["streams"]:
            num, den = map(int, stream["time_base"].split("/"))
            clock = await db.scalar(
                t.streams.insert()
                .values(
                    **source,
                    ordinal=stream["index"],
                    kind=stream["codec_type"],
                    codec=stream["codec_name"],
                    tb_num=num,
                    tb_den=den,
                    origin_pts=stream.get("start_pts", 0),
                    details=stream,
                )
                .returning(t.streams.c.id)
            )
            await db.execute(
                t.maps.insert().values(
                    **scope(job),
                    stream_id=clock,
                    continuity_id="0",
                    src_start=stream.get("start_pts", 0),
                    src_end=stream.get("start_pts", 0) + stream["duration_ts"],
                    output_end=rev.duration_ms,
                    slope_num=1,
                    slope_den=1,
                )
            )
        annotation = await db.scalar(
            t.streams.insert()
            .values(
                **source,
                ordinal=-1,
                kind="subtitle",
                codec="srt",
                tb_num=1,
                tb_den=1000,
                language=side.language,
                details={},
            )
            .returning(t.streams.c.id)
        )
        partition = await db.scalar(
            t.partitions.insert()
            .values(
                **source,
                **span(0, rev.duration_ms),
                clock_ref=annotation,
                digest=digest(rows),
                channel="subtitle",
            )
            .returning(t.partitions.c.id)
        )
        for start, end, text in rows:
            bounds = span(start, end)
            segment, observation = uuid4(), uuid4()
            await db.execute(
                t.segments.insert().values(
                    **source, **bounds, id=segment, level="cue", segmentation_version="srt-1"
                )
            )
            await db.execute(
                t.observations.insert().values(
                    **source,
                    **bounds,
                    id=observation,
                    partition_id=partition,
                    stream_id=annotation,
                    text=text,
                    language=side.language,
                    channel="subtitle",
                    provider_key="srt-1",
                    provenance="sidecar",
                    uncertainty={"start": [0, 0], "end": [0, 0]},
                )
            )
            await db.execute(
                t.links.insert().values(
                    **scope(job), segment_id=segment, observation_id=observation
                )
            )
        await db.execute(
            t.coverage.insert().values(
                **source,
                **span(0, rev.duration_ms),
                channel="subtitle",
                predicate_class="supplied_text",
                state="observed",
                method="srt-1",
            )
        )
        lib = t.libraries.c
        parent = await db.scalar(select(lib.active_generation_id).where(lib.id == job.library_id))
        generation = await db.scalar(
            t.generations.insert()
            .values(**scope(job), parent_id=parent, state="published", model_set="fixture")
            .returning(t.generations.c.id)
        )
        pub = t.publications.c
        if parent:
            from sqlalchemy import literal

            await db.execute(
                t.publications.insert().from_select(
                    ["tenant_id", "library_id", "generation_id", "partition_id", "checks"],
                    select(
                        pub.tenant_id,
                        pub.library_id,
                        literal(generation),
                        pub.partition_id,
                        pub.checks,
                    ).where(pub.generation_id == parent),
                )
            )
        await db.execute(
            t.publications.insert().values(
                **scope(job),
                generation_id=generation,
                partition_id=partition,
                checks={"rows": len(rows)},
            )
        )
        await db.execute(
            t.sources.update().where(t.sources.c.id == rev.video_id).values(state="published")
        )
        await db.execute(
            t.libraries.update()
            .where(lib.id == job.library_id)
            .values(active_generation_id=generation)
        )
        await event(db, job, "generation.published", generation)

    await commit(job, cues, publish)
