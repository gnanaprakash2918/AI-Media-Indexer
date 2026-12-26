"""Content-free events shared by HTTP requests, jobs and local model adapters."""

import asyncio
import logging
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import iscoroutinefunction

from .fields import EVENTS, record
from .output import LOGGER, configured

__all__ = ["configured", "elapsed", "emit", "fusion_summary", "record", "scope", "stats", "tracked"]


@dataclass
class Counters:
    db_queries: int = 0
    db_ms: float = 0
    policy_checks: int = 0
    denials: int = 0

    def summary(self):
        return {k: v for k, v in vars(self).items() if v}


_context: ContextVar[dict | None] = ContextVar("log_context", default=None)
stats: ContextVar[Counters | None] = ContextVar("log_stats", default=None)


@contextmanager
def scope(**fields):
    # Each request or worker attempt owns its counters. Child tasks inherit
    # the scope, including work submitted via asyncio.to_thread.
    context = _context.set(record(**fields))
    counters = Counters()
    token = stats.set(counters)
    try:
        yield counters
    finally:
        stats.reset(token)
        _context.reset(context)


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def emit(event: str, level: int = logging.INFO, **fields):
    if not LOGGER.isEnabledFor(level) or event not in EVENTS:
        return
    context = _context.get() or {}
    if event in ("job.queued", "job.duplicate") and "job_id" in context:
        # The child has no attempt until claim. Keep the producer trace separate.
        context = record(
            parent_job_id=context["job_id"], parent_attempt_id=context.get("attempt_id")
        )
    data = {"event": event, **context, **record(**fields)}
    if event == "service.ready" and "workers" in data:
        data["message"] = "Worker ready"
    LOGGER.log(level, event, extra={"payload": data})


def fusion_summary(items, missing, *, frames, unindexed=0, **metrics):
    # Each channel counts once per returned moment. No match values leave retrieval.
    votes = Counter(name for item in items for name in item.get("matches", {}))
    emit(
        "search.fused",
        logging.WARNING if missing or unindexed else logging.INFO,
        frames=frames,
        results=len(items),
        missing=len(missing),
        gaps=missing,
        unindexed=unindexed,
        hits=dict(votes),
        **metrics,
    )


@contextmanager
def operation(fn):
    start = time.perf_counter()
    emit("operation.start", logging.DEBUG, operation=fn)
    try:
        yield
    except asyncio.CancelledError:
        emit("operation.cancelled", logging.DEBUG, operation=fn, elapsed_ms=elapsed(start))
        raise
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        expected = isinstance(status, int) and status < 500
        emit(
            "operation.failed",
            logging.DEBUG if expected else logging.WARNING,
            operation=fn,
            error=exc,
            status=status,
            elapsed_ms=elapsed(start),
        )
        raise
    else:
        emit("operation.end", logging.DEBUG, operation=fn, elapsed_ms=elapsed(start))


def tracked(fn):
    """Measure a boundary without ever inspecting arguments or return values."""
    if iscoroutinefunction(fn):

        @wraps(fn)
        async def asynchronous(*args, **kwargs):
            with operation(fn):
                return await fn(*args, **kwargs)

        return asynchronous

    @wraps(fn)
    def synchronous(*args, **kwargs):
        with operation(fn):
            return fn(*args, **kwargs)

    return synchronous


def decision(fn):
    """Count permission results without recording subjects or source identifiers."""

    @wraps(fn)
    async def checked(*args, **kwargs):
        allowed = await fn(*args, **kwargs)
        counters = stats.get()
        if counters:
            counters.policy_checks += 1
            counters.denials += int(not allowed)
        if not allowed:
            emit("policy.denied", logging.DEBUG, operation=fn)
        return allowed

    return checked
