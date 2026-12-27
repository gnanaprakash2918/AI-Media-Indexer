import asyncio
import hashlib
import json
import subprocess
from fractions import Fraction
from itertools import batched
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from uuid import uuid4

from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.scope import scope, within
from indexer.db.session import engine, settings
from indexer.domain.errors import Conflict
from indexer.media.boundaries import LEVELS, hierarchy
from indexer.media.intake import verified_source
from indexer.media.subtitles import parse
from indexer.policy.decide import decide
from indexer.providers import clips
from indexer.providers.local import (
    SPEECH_PYTHON,
    enabled,
    image_space,
    model_environment,
    speech_codec,
    speech_enabled,
    stop,
)
from indexer.search.coverage import active_cues
from indexer.search.cues import active_edit, active_ids
from indexer.storage import discard, store
from indexer.storage.base import new_key
from indexer.storage.local import Local
from indexer.telemetry import emit, tracked
from indexer.worker.progress import environment
from indexer.worker.scheduler import lock_library
from indexer.worker.staging import FrameStage, OutlineStage

from ..scheduler import commit, digest, enqueue, event, fenced
from . import text as captions
from . import vision


@tracked
def preview(path, target, info):
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    options = []
    if video:
        options += ["-map", f"0:{video['index']}"]
        if video["codec_name"] == "h264" and video.get("pix_fmt") == "yuv420p":
            options += ["-c:v", "copy"]
        else:
            options += [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            ]
    if audio:
        # Preserve a delayed audio track for recognizers that consume PCM
        # by sample count and therefore cannot see the MP4 edit list.
        options += ["-af", "aresample=async=1:first_pts=0"]
        options += ["-map", f"0:{audio['index']}", "-c:a", "aac", "-ac", "2", "-b:a", "160k"]
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,wav,mp3",
            "-i",
            str(path),
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            *options,
            "-movflags",
            "+faststart",
            str(target),
        ],
        timeout=18000,
        check=True,
        stderr=subprocess.DEVNULL,
    )
    return bool(video), bool(audio)


@tracked
def recognize(target, language, duration):
    if not speech_enabled():
        raise ValueError("Local speech unavailable")
    emit("provider.start", provider="speech")
    result = subprocess.run(
        [
            str(SPEECH_PYTHON.resolve()),
            "-m",
            "tools.local_speech",
            str(target),
            language,
            str(duration),
        ],
        timeout=max(18000, duration // 1000 + 900),
        check=True,
        env=model_environment(environment()),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    data = json.loads(result.stdout)
    cues = [
        (start, min(end, duration), text, locale)
        for (start, end, text), locale in zip(
            data["cues"],
            data.get("cue_languages", [data["language"]] * len(data["cues"])),
            strict=True,
        )
        if 0 <= start < min(end, duration) and text.strip()
    ]
    emit("provider.batch", provider="speech", cues=len(cues))
    return data["language"], cues


@tracked
def prepare(rev, side, language, report, save):
    backend = store()
    with TemporaryDirectory() as scratch:
        target = Path(scratch) / "preview.mp4"
        with verified_source(backend, rev) as (path, info):
            if info["duration_ms"] != rev.duration_ms:
                raise ValueError("Review duration mismatch")
            video, audio = preview(path, target, info)
        cues = []
        if side or audio:
            report("job.analyzing")
        if side:
            data = backend.read_range(
                side.object_ref, 0, side.size, backend.stat(side.object_ref)[1]
            )
            if hashlib.sha256(data).hexdigest() != side.expected_digest:
                raise ValueError("Changed subtitle")
            cues = list(parse(data.decode("utf-8-sig")))
            language = side.language
            if not cues or any(end > rev.duration_ms for _, end, _ in cues):
                raise ValueError("Invalid source time")
        elif audio:
            language, cues = recognize(target, language, rev.duration_ms)
        report("job.saving")
        key, size, version = save(target)
        return (
            info,
            language,
            cues,
            {
                "object_ref": key,
                "size": size,
                "version": version,
                "mime": "video/mp4" if video else "audio/mp4",
            },
        )


def span(start, end):
    return {
        "start_ms": start,
        "end_ms": end,
        "start_pts": start,
        "end_pts": end,
        "continuity_id": "0",
    }


async def save_cues(db, source, rows, partition, annotation, method, language, side):
    """Batch by dependency within the publication transaction, preserving vector order."""
    ids = []
    for batch in batched(rows, 512):
        segments = []
        observations = []
        links = []
        for start, end, text, *languages in batch:
            bounds = span(start, end)
            segment, observation = uuid4(), uuid4()
            ids.append(observation)
            segments.append(
                {**source, **bounds, "id": segment, "level": "cue", "segmentation_version": method}
            )
            observations.append(
                {
                    **source,
                    **bounds,
                    "id": observation,
                    "partition_id": partition,
                    "stream_id": annotation,
                    "text": text,
                    "language": languages[0] if languages else language,
                    "channel": "subtitle",
                    "provider_key": method,
                    "provenance": "sidecar" if side else "asr",
                    "uncertainty": {"start": [0, 0], "end": [0, 0]}
                    if side
                    else {"timing": "estimated"},
                }
            )
            links.append({**scope(source), "segment_id": segment, "observation_id": observation})
        await db.execute(t.segments.insert(), segments)
        await db.execute(t.observations.insert(), observations)
        await db.execute(t.links.insert(), links)
    return ids


async def encode_features(texts, path, duration, progress, cuts, vectors):
    """Use one encoder process for this job, checking policy before each stage."""
    try:
        caption_vectors = []
        if texts:
            await progress("job.embedding")
            caption_vectors = await captions.encode(texts, progress)
        if path is not None:
            await progress("job.frames")
            await vision.encode(path, duration, progress, cuts, sink=vectors)
        return caption_vectors
    finally:
        stop()


async def save_preview(job, reservation, path):
    task, stage, target = reservation
    backend = store()

    def write():
        with path.open("rb") as stream:
            key = backend.promote(backend.put_staged(stream, key=stage), target=target)
        return key, *backend.stat(key)

    # Keep a sweep from unlinking either object while the storage adapter
    # writes. Only the reservation is locked, never the job or library.
    async with engine.begin() as db:
        d = t.disposals.c
        if not await db.scalar(
            select(d.id).where(d.id == task, d.attempt_id == job.attempt_id).with_for_update()
        ) or not await db.scalar(select(t.jobs.c.id).where(fenced(job))):
            raise Conflict
        writer = asyncio.create_task(asyncio.to_thread(write))
        try:
            return await asyncio.shield(writer)
        except asyncio.CancelledError:
            # Cancellation does not interrupt a blocking object-store write.
            await writer
            raise


async def index(job, *, database=None):
    if database is None:
        database = engine
    reservation = None
    if job.stage not in ("reindex", "frames", "embeddings"):
        stage, target = new_key(), new_key("derived")
        async with engine.begin() as db:
            task = await discard.queue(db, job, [stage, target], attempt_id=job.attempt_id)
        reservation = task, stage, target
    try:
        await run_index(job, reservation, database)
    except BaseException:
        if reservation:
            await discard.drain(reservation[0], failed_attempt=job.attempt_id)
        raise


async def run_index(job, reservation, database):
    with (
        SpooledTemporaryFile(max_size=16 << 20) as frames,
        SpooledTemporaryFile(max_size=4 << 20) as timeline,
        SpooledTemporaryFile(max_size=4 << 20) as clip_file,
    ):
        await build_index(
            job,
            FrameStage(frames),
            OutlineStage(timeline),
            FrameStage(clip_file),
            reservation,
            database,
        )


async def build_index(job, vectors, outline, clip_vectors, reservation, database):
    rebuilding = reservation is None
    side = original_language = existing = None
    async with database.begin() as db:
        if not await decide(db, job, job.revision_id, "process", None, job.epoch):
            raise ValueError("Missing review")
        rev = (
            await db.execute(
                select(t.revisions).where(
                    within(t.revisions, job), t.revisions.c.id == job.revision_id
                )
            )
        ).one()
        uploads = select(t.uploads).where(within(t.uploads, job), t.uploads.c.revision_id == rev.id)
        if not rebuilding or job.stage == "reindex":
            side = (await db.execute(uploads.where(t.uploads.c.kind == "subtitle"))).one_or_none()
        if rebuilding:
            existing = (
                await db.execute(
                    select(t.renditions).where(
                        within(t.renditions, job), t.renditions.c.revision_id == rev.id
                    )
                )
            ).one_or_none()
        elif not side:
            original_language = await db.scalar(
                uploads.with_only_columns(t.uploads.c.language).where(t.uploads.c.kind == "media")
            )

    async def progress(topic=None):
        # Reuse the lane's pool, but release locks and recheck lease and
        # processing authority in a new transaction for every batch.
        async with database.begin() as db:
            if topic:
                # Acquire the publication lock before a shared review lock.
                await lock_library(db, job)
            if not await db.scalar(select(t.jobs.c.id).where(fenced(job))):
                raise Conflict
            if not await decide(db, job, rev.id, "process", None, job.epoch):
                raise Conflict
            if topic:
                await event(db, job, topic, job.id)

    loop = asyncio.get_running_loop()

    def report(topic):
        asyncio.run_coroutine_threadsafe(progress(topic), loop).result()

    await progress("job.preparing")
    backend = store()
    projected: list = []
    if rebuilding:
        if (
            not existing
            or not isinstance(backend, Local)
            or backend.stat(existing.object_ref) != (existing.size, existing.version)
        ):
            raise ValueError("No current local media")
        info: dict = {"streams": []}
        rendition = dict(existing._mapping)
        language = job.input_version.split(":")[0]
        cues = []
        if job.stage == "embeddings":
            if not enabled("text_index") and not enabled():
                raise RuntimeError("Missing encoders")
            async with database.begin() as db:
                if not await decide(db, job, rev.id, "process", None, job.epoch):
                    raise Conflict
                projected = list(await db.execute(active_cues(job, rev.id)))
        if job.stage == "reindex":
            if side:
                raise ValueError("Preserve existing transcript")
            await progress("job.analyzing")
            language, cues = await asyncio.to_thread(
                recognize, backend.path(existing.object_ref), language, rev.duration_ms
            )
            if not cues:
                raise ValueError("Preserve existing transcript")
    else:

        def save(path):
            return asyncio.run_coroutine_threadsafe(
                save_preview(job, reservation, path), loop
            ).result()

        info, language, cues, rendition = await asyncio.to_thread(
            prepare, rev, side, original_language, report, save
        )
    method = "srt-1" if side else "playback" if job.stage == "playback" else speech_codec()
    texts = []
    if enabled("text_index"):
        texts = [r.text for r in projected] if projected else [c[2] for c in cues]
    cuts: set[int] = set()
    path = None
    if enabled() and isinstance(backend, Local) and rendition["mime"] == "video/mp4":
        path = backend.path(rendition["object_ref"])
    caption_vectors = await encode_features(texts, path, rev.duration_ms, progress, cuts, vectors)
    clip_model = settings.clip_model
    if path is not None and clip_model != "off" and clips.allowed():
        await progress("job.clips")
        await clips.encode(clip_model, path, rev.duration_ms, progress, clip_vectors)
    del texts
    if job.stage == "frames" and not vectors:
        raise ValueError("No visual encoder")
    if vectors or not rebuilding or job.stage == "reindex":
        await progress("job.timeline")
        times = [(cue[0], cue[1]) for cue in cues]
        if job.stage in ("frames", "embeddings"):
            async with database.begin() as db:
                if not await decide(db, job, rev.id, "process", None, job.epoch):
                    raise Conflict
                o = t.observations.c
                current = (
                    active_ids(job, rev.id)
                    .with_only_columns(o.start_ms, o.end_ms)
                    .order_by(o.start_ms, o.id)
                )
                times = [(a, b) for a, b in await db.execute(current)]
        # Compute outside the write transaction. Fence publication together
        # with the same version of frames and cues, including rebuilds.
        rows = hierarchy(
            rev.id, rev.duration_ms, vectors, times, image_space() if vectors else "clock", cuts
        )
        preparing = asyncio.create_task(asyncio.to_thread(outline.extend, rows))
        try:
            await asyncio.shield(preparing)
        finally:
            # Do not close the temporary streams under an active reader.
            await asyncio.gather(preparing, return_exceptions=True)
        cuts.clear()
    emit(
        "job.indexed",
        cues=len(cues) + len(projected),
        frames=vectors.count,
        count=len(caption_vectors),
        unit="embeddings",
    )
    await progress("job.publishing")

    async def publish(db, job, rows):
        source = dict(**scope(job), revision_id=rev.id)
        if outline:
            seg = t.segments.c
            await db.execute(
                t.segments.delete().where(
                    within(t.segments, job), seg.revision_id == rev.id, seg.level.in_(LEVELS)
                )
            )
            for batch in batched(outline, 512):
                await db.execute(t.segments.insert(), [scope(job) | item for item in batch])
        if vectors:
            await vision.save(db, job, vectors)
        if clip_vectors:
            await vision.save(db, job, clip_vectors, space=clips.space(clip_model))
        if job.stage == "embeddings":
            if (await db.execute(active_cues(job, rev.id))).all() != projected:
                raise ValueError("Transcript changed while encoding")
            await captions.save(
                db, job, [c.id for c in projected], [c.version for c in projected], caption_vectors
            )
            return
        if job.stage == "frames":
            return
        if not rebuilding:
            d = t.disposals.c
            if not await db.scalar(
                t.disposals.delete()
                .where(d.id == reservation[0], d.attempt_id == job.attempt_id)
                .returning(d.id)
            ):
                raise Conflict
            await db.execute(t.renditions.insert().values(**source, **rendition))
        elif await db.scalar(active_edit(job, rev.id)):
            raise ValueError("Preserve manual edits")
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
                    src_end=stream.get("start_pts", 0)
                    + stream.get(
                        "duration_ts", max(1, round(Fraction(rev.duration_ms * den, 1000 * num)))
                    ),
                    output_end=rev.duration_ms,
                    slope_num=1,
                    slope_den=1,
                )
            )
        ordinal = await db.scalar(
            select(func.min(t.streams.c.ordinal)).where(t.streams.c.revision_id == rev.id)
        )
        annotation = await db.scalar(
            t.streams.insert()
            .values(
                **source,
                ordinal=min(0, ordinal or 0) - 1,
                kind="subtitle",
                codec="srt" if side else method,
                tb_num=1,
                tb_den=1000,
                language=language,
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
        ids = await save_cues(db, source, rows, partition, annotation, method, language, bool(side))
        await captions.save(db, job, ids, [0] * len(ids), caption_vectors)
        await db.execute(
            t.coverage.insert().values(
                **source,
                **span(0, rev.duration_ms),
                channel="subtitle",
                predicate_class="supplied_text" if side else "speech",
                state="observed" if rows else "unavailable",
                method=method,
            )
        )
        lib = t.libraries.c
        parent = await db.scalar(select(lib.active_generation_id).where(lib.id == job.library_id))
        generation = await db.scalar(
            t.generations.insert()
            .values(**scope(job), parent_id=parent, state="published", model_set=method)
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
                    ).where(
                        pub.generation_id == parent,
                        pub.partition_id.not_in(
                            select(t.partitions.c.id).where(
                                t.partitions.c.revision_id == rev.id,
                                t.partitions.c.channel == "subtitle",
                            )
                        ),
                    ),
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
        if not rebuilding:
            # Queue only explicit, still permitted selections. The source,
            # rendition and dependent jobs become visible atomically.
            from indexer.policy.tracks import METHODS, permitted

            review = t.reviews.c
            selected = await db.scalars(
                select(review.purpose).where(
                    within(t.reviews, job),
                    review.revision_id == rev.id,
                    review.epoch == job.epoch,
                    review.purpose.in_(list(METHODS)),
                )
            )
            for kind in sorted(set(selected)):
                if await permitted(db, job, rev.id, kind):
                    await enqueue(db, job, job.epoch, kind, "analysis/" + str(job.id), rev.id)

    await commit(job, [(c.id, c.version) for c in projected] if projected else cues, publish)
