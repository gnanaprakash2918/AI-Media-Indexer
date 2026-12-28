"""Four-second clip embeddings. Preserve sampled-frame retrieval as a separate space."""

import asyncio
import base64
import io
import json
import math
from contextlib import closing, suppress
from functools import lru_cache
from itertools import batched
from pathlib import Path

from indexer.db.session import settings
from indexer.media.decode import frames
from indexer.providers.grounding import PYTHON
from indexer.providers.local import unpack

WINDOW = 4000
STRIDE = 2000
BATCH = 2


@lru_cache
def manifest():
    return json.loads(Path("profiles/clip_models.json").read_bytes())


def space(key):
    if key not in ("gemma", "qwen"):
        raise ValueError("Unknown clip embedding model")
    return f"video-{key}-768-v1-4s-2s-1fps/" + manifest()[key]["revision"]


def allowed():
    return (
        settings.local_retrieval
        and settings.auth_mode == "local"
        and settings.profile == "fixture"
        and settings.object_backend == "local"
    )


def active_space():
    key = settings.clip_model
    return space(key) if key != "off" and allowed() else None


def reranker_available():
    if not settings.multimodal_rerank or not allowed() or not PYTHON.is_file():
        return False
    spec = manifest()["rerank"]
    root = Path(".local/models/clips/rerank") / spec["revision"]
    # The isolated worker checks every pinned digest before loading.
    try:
        return all((root / name).stat().st_size == f["size"] for name, f in spec["files"].items())
    except OSError:
        return False


def validate_scores(scores, count):
    if (
        not isinstance(scores, list)
        or len(scores) != count
        or any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in scores
        )
    ):
        raise ValueError("Invalid clip verdict")
    return scores


def windows(duration):
    start = 0
    while start < duration:
        end = min(start + WINDOW, duration)
        yield start, end
        if end == duration:
            break
        start += STRIDE


def picture(frame):
    if frame.rotation % 90:
        raise ValueError("Unsupported rotation")
    image = frame.to_image()
    if frame.rotation:
        image = image.rotate(frame.rotation, expand=True)
    image.thumbnail((512, 512))
    result = io.BytesIO()
    image.save(result, format="JPEG", quality=91)
    return base64.b64encode(result.getvalue()).decode()


def sample(path, duration, only=None):
    """Hold the last displayed frame at each half-second offset. Never cross the end."""
    start = 0 if only is None else only
    end = duration if only is None else min(start + WINDOW, duration)
    with closing(frames(path, start, end, allowed=(0, duration), scan=only is None)) as decoded:
        upcoming = next(decoded, None)
        if upcoming is None:
            raise ValueError("Missing video frames")
        previous = None
        saved = None
        cache = {}
        for relative, last in windows(end - start):
            a, b = relative + start, last + start
            ticks = [min(b - 1, a + n) for n in (500, 1500, 2500, 3500)]
            for at in ticks:
                if at in cache:
                    continue
                while upcoming and upcoming[0] <= at:
                    previous = upcoming
                    saved = None
                    upcoming = next(decoded, None)
                if saved is None:
                    if previous is None:
                        raise ValueError("Uncovered clip")
                    saved = picture(previous[1])
                cache[at] = saved
            yield a, [cache[at] for at in ticks]
            cache = {at: cache[at] for at in ticks if at >= a + STRIDE}


def vectors(result, count):
    return unpack(base64.b64decode(result["vectors"], validate=True), count)


class Encoder:
    """One model per bounded operation. Closing the pipe frees GPU memory."""

    def __init__(self, key):
        self.key = key
        self.process: asyncio.subprocess.Process | None = None

    async def predict(self, data):
        if not allowed():
            raise RuntimeError("Local clip processing disabled")
        raw = json.dumps(data).encode()
        if len(raw) > 4 * 1024**2:
            raise ValueError("Clip request too large")
        if self.process is None:
            self.process = await asyncio.create_subprocess_exec(
                str(PYTHON.resolve()),
                "-m",
                "tools.clip_models",
                "serve",
                self.key,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=65536,
            )
        p = self.process
        assert p.stdin and p.stdout
        async with asyncio.timeout(135):
            p.stdin.write(raw + b"\n")
            await p.stdin.drain()
            line = await p.stdout.readline()
        if not line:
            raise RuntimeError("Clip model unavailable")
        return json.loads(line)

    async def aclose(self):
        if self.process is not None:
            p, self.process = self.process, None
            if p.stdin:
                p.stdin.close()
            try:
                await asyncio.wait_for(p.wait(), 4)
            except TimeoutError:
                if p.returncode is None:
                    p.kill()
                await p.wait()


class MomentReranker:
    """Reuse weights briefly between Fast searches. The caller owns AGENT_LOCK."""

    def __init__(self):
        self.model = Encoder("rerank")
        self.timer: asyncio.TimerHandle | None = None
        self._draining: asyncio.Task | None = None

    def stop(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        proc, self.model.process = self.model.process, None
        if proc and proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        if proc:
            # The idle timer is synchronous. Keep the drain task until the
            # next comparison or shutdown, even if the child already exited.
            self._draining = asyncio.create_task(proc.communicate())

    async def _drain(self):
        if self._draining is not None:
            await asyncio.shield(self._draining)
            self._draining = None

    async def shutdown(self):
        self.stop()
        await self._drain()

    async def compare(self, query, visual, images, contexts, *, sequences=None):
        if self.timer:
            self.timer.cancel()
        await self._drain()
        try:
            async with asyncio.timeout(60):
                if sequences is not None:
                    result = await self.model.predict(
                        {"queries": [visual], "clips": sequences, "ordered": True}
                    )
                    scores = validate_scores(result["scores"], len(sequences))
                    return scores, scores
                pixels = await self.model.predict({"queries": [visual], "images": images})
                vision = validate_scores(pixels["scores"], len(images))
                joint = vision
                if any(contexts) or query != visual:
                    result = await self.model.predict(
                        {"queries": [query], "images": images, "contexts": contexts}
                    )
                    joint = validate_scores(result["scores"], len(images))
        except BaseException:
            # Discard the pipe too. A late result must never reach another search.
            await self.shutdown()
            raise
        self.timer = asyncio.get_running_loop().call_later(30, self.stop)
        return vision, joint


moments = MomentReranker()


async def encode(key, path, duration, check, sink, *, encoder=None):
    """Stream staged batches under the existing job fence, including the final short clip."""
    from indexer.worker.progress import measure

    model = encoder or Encoder(key)
    count = 0
    try:
        with closing(sample(path, duration)) as samples:
            iterator = batched(samples, BATCH)
            while True:
                await check()
                pending = asyncio.create_task(asyncio.to_thread(next, iterator, None))
                try:
                    batch = await asyncio.shield(pending)
                finally:
                    await asyncio.gather(pending, return_exceptions=True)
                if not batch:
                    break
                times, pictures = zip(*batch, strict=True)
                raw = await model.predict({"clips": pictures})
                sink.append((list(times), vectors(raw, len(times)).astype("<f4").tobytes()))
                count += len(times)
                measure("clips", count, min(duration, times[-1] + WINDOW), duration)
        if not sink:
            raise ValueError("No windows encoded")
    finally:
        if encoder is None:
            await model.aclose()
