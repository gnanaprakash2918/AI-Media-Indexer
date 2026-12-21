"""Trace complete ASGI responses including partial streams without reading their content."""

import asyncio
import logging
import time
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import elapsed, emit
from . import scope as trace_scope


class RequestLog:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = str(uuid4())
        start = time.perf_counter()
        method = scope["method"]
        status, sent, received = 0, 0, 0
        disconnected = False
        complete = False

        async def incoming() -> Message:
            nonlocal received, disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            received += len(message.get("body", b""))
            return message

        async def outgoing(message: Message):
            nonlocal status, sent, complete
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                headers["Cache-Control"] = "no-store"
                headers["X-Content-Type-Options"] = "nosniff"
                emit(
                    "http.open",
                    logging.DEBUG,
                    method=method,
                    operation=scope.get("endpoint"),
                    status=status,
                    elapsed_ms=elapsed(start),
                )
            await send(message)
            if message["type"] == "http.response.body":
                sent += len(message.get("body", b""))
                complete = not message.get("more_body", False)

        with trace_scope(request_id=request_id) as counters:
            emit("http.start", logging.DEBUG, method=method)
            event = "http.complete"
            error = None
            try:
                await self.app(scope, incoming, outgoing)
                if disconnected and not complete:
                    event = "http.cancelled"
            except ClientDisconnect:
                event = "http.cancelled"
            except asyncio.CancelledError:
                event = "http.cancelled"
                raise
            except Exception as exc:  # noqa: BLE001 - sanitize errors at the service boundary
                event = "http.failed"
                error = exc
                if status:
                    # A stream cannot change its response headers after the first byte.
                    # Abort it without forwarding exception text to the server.
                    raise RuntimeError("Response stream failed") from None
                response = JSONResponse({"detail": "Internal server error"}, status_code=500)
                await response(scope, incoming, outgoing)
            finally:
                endpoint = scope.get("endpoint")
                quiet = getattr(endpoint, "__name__", "") in {
                    "health",
                    "readiness",
                    "events",
                    "media",
                    "status",
                    "job_info",
                    "jobs",
                    "inspect",
                }
                if event == "http.cancelled":
                    level, outcome = logging.DEBUG, "cancelled"
                elif event == "http.failed" or status >= 500:
                    level, outcome = logging.ERROR, "failed"
                elif status >= 400:
                    level = logging.WARNING
                    outcome = "denied" if status in (401, 403, 404) else "failed"
                else:
                    level, outcome = logging.DEBUG if quiet else logging.INFO, "success"
                emit(
                    event,
                    level,
                    method=method,
                    operation=endpoint,
                    status=status,
                    outcome=outcome,
                    elapsed_ms=elapsed(start),
                    bytes_sent=sent,
                    bytes_received=received,
                    error=error,
                    **counters.summary(),
                )
