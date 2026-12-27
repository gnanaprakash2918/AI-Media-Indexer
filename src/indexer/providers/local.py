"""Bounded IPC with one local CUDA owner per API process, only on reviewed media."""

import asyncio
import base64
import json
import logging
import os
import time
from functools import cache
from pathlib import Path

import numpy as np

from indexer.db.session import settings
from indexer.providers import model_files
from indexer.telemetry import elapsed, emit

PYTHON = Path(".local/encoders/Scripts/python.exe")
_lock = asyncio.Lock()
_process: asyncio.subprocess.Process | None = None
_timer: asyncio.TimerHandle | None = None
_owner: asyncio.AbstractEventLoop | None = None


SPEECH_PYTHON = Path(".local/inference/Scripts/python.exe")


@cache
def active_models():
    """Keep the same space IDs for the lifetime of the API or indexing worker."""
    return model_files.manifest()


def model_environment(env=None):
    return {**(env or os.environ), "INDEXER_MODEL_SET": model_files.revision(active_models())}


def installed(channel: str):
    try:
        spec = active_models()[channel]
        base = model_files.directory(channel, spec)
        return all(
            (base / name).stat().st_size == entry["size"] for name, entry in spec["files"].items()
        )
    except (OSError, KeyError, ValueError):
        return False


def speech_enabled():
    return (
        settings.profile == "fixture"
        and settings.auth_mode == "local"
        and SPEECH_PYTHON.is_file()
        and installed("speech")
    )


def enabled(channel: str = "image"):
    return (
        settings.profile == "fixture"
        and settings.local_retrieval
        and PYTHON.is_file()
        and channel in ("image", "text_index", "reranker")
        and installed(channel)
    )


def validate_result(row, times):
    idx, score = row["nearest"], row["score"]
    if (
        type(idx) is not int
        or not 0 <= idx < len(times)
        or type(score) is not float
        or not -1.00001 <= score <= 1.00001
    ):
        raise ValueError("Invalid retrieval")
    return {"start_ms": times[idx], "score": round(score, 4)}


def stop():
    global _process, _timer
    if _timer:
        _timer.cancel()
        _timer = None
    if _process and _process.returncode is None:
        try:
            emit("provider.stop", logging.DEBUG, provider="encoders")
            _process.kill()
        except ProcessLookupError:
            pass
    _process = None


async def shutdown():
    """Release the encoder while its owning loop can still drain the pipes."""
    global _owner, _lock
    if _owner is not None and _owner is not asyncio.get_running_loop():
        return
    async with _lock:
        process = _process
        stop()
        if process is not None:
            await process.communicate()
        _owner = None
        _lock = asyncio.Lock()


async def rank(request, times):
    start = time.perf_counter()
    channel = request["channel"]
    provider = channel if channel in ("image", "reranker") else "text_index"
    mode = request.get("operation", "compare")
    try:
        result = await _rank(request, times)
    except Exception as exc:
        emit(
            "provider.failed",
            logging.ERROR,
            provider=provider,
            mode=mode,
            count=len(times),
            error=exc,
            elapsed_ms=elapsed(start),
        )
        raise
    emit(
        "provider.batch",
        logging.DEBUG,
        provider=provider,
        mode=mode,
        count=len(times),
        elapsed_ms=elapsed(start),
    )
    return result


async def _rank(request, times):
    global _process, _timer, _owner, _lock
    channel = request["channel"]
    if not enabled(channel if channel in ("image", "reranker") else "text_index"):
        raise ValueError
    loop = asyncio.get_running_loop()
    if _owner is not None and _owner is not loop:
        if not _owner.is_closed() and (_process is not None or _lock.locked()):
            raise RuntimeError("Local encoder is busy on another event loop")
        stop()
        _lock = asyncio.Lock()
    _owner = loop
    async with asyncio.timeout(70), _lock:
        if _timer:
            _timer.cancel()
        try:
            if _process is None or _process.returncode is not None:
                emit(
                    "provider.start",
                    provider=channel if channel in ("image", "reranker") else "text_index",
                )
                _process = await asyncio.create_subprocess_exec(
                    str(PYTHON.resolve()),
                    "-m",
                    "tools.local_rank",
                    env=model_environment(),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    limit=128 * 1024,
                )
            assert _process.stdin and _process.stdout
            _process.stdin.write(json.dumps(request).encode() + b"\n")
            await _process.stdin.drain()
            line = await _process.stdout.readline()
            if not line:
                raise RuntimeError("Local encoder exited without a result")
            row = json.loads(line)
            if channel == "reranker":
                scores = np.asarray(row["scores"], dtype=float)
                if scores.shape != (len(times),) or not np.isfinite(scores).all():
                    raise ValueError("Invalid cross-encoder result")
                return scores.tolist()
            if request.get("operation") == "text_vectors":
                return unpack(base64.b64decode(row["vectors"], validate=True), len(times), 1024)
            if request.get("operation") in ("question", "questions", "frames"):
                return unpack(base64.b64decode(row["vectors"], validate=True), len(times))
            return validate_result(row, times)
        except (Exception, asyncio.CancelledError):
            stop()
            raise
        finally:
            if _process is not None:
                _timer = loop.call_later(5, stop)


def unpack(raw, count, dimension=768):
    matrix = np.frombuffer(raw, dtype="<f4").reshape(count, dimension)
    if not np.isfinite(matrix).all() or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=0.002
    ):
        raise ValueError("Invalid frame embedding")
    return matrix


def image_space():
    return "siglip2-224-normalized/" + active_models()["image"]["revision"]


def text_space():
    return "bge-m3-normalized/" + active_models()["text_index"]["revision"]


def speech_codec():
    revision = active_models()["speech"]["revision"]
    if revision.startswith("local-"):
        return "whisper-" + revision
    return "whisper-large-v3-turbo"


def automatic_speech(codec):
    return (codec == "whisper-large-v3-turbo") | codec.startswith("whisper-local-")
