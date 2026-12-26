"""Measure database calls without capturing statements, parameters or result rows."""

import asyncio
import logging
import time

from sqlalchemy import event

from . import elapsed, emit, stats


def instrument(engine):
    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def start(conn, cursor, statement, parameters, context, executemany):
        context._indexer_start = time.perf_counter()

    @event.listens_for(engine.sync_engine, "after_cursor_execute")
    def finish(conn, cursor, statement, parameters, context, executemany):
        duration = elapsed(context._indexer_start)
        counters = stats.get()
        if counters:
            counters.db_queries += 1
            counters.db_ms += duration
        if duration >= 500:
            emit("database.slow", logging.WARNING, elapsed_ms=duration)

    event.listen(engine.sync_engine, "handle_error", report_error)


def report_error(context):
    error = context.original_exception
    # The progress monitor and heartbeat may still be querying when a job finishes.
    if isinstance(error, asyncio.CancelledError):
        emit("database.cancelled", logging.DEBUG)
    else:
        emit("database.failed", logging.ERROR, error=error)
