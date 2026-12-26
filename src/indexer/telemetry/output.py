"""Service-owned handlers. Do not attach to root or to provider IPC streams."""

import json
import logging
import os
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER = logging.getLogger("indexer.events")
COLORS = {"DEBUG": "36", "INFO": "32", "WARNING": "33", "ERROR": "31", "CRITICAL": "1;97;45"}


def file_unavailable():
    LOGGER.error("service.log_unavailable", extra={"payload": {"event": "service.log_unavailable"}})


class ServiceFile(RotatingFileHandler):
    def handleError(self, record):
        # Avoid an unsanitized logging traceback, then keep the terminal running.
        self.setLevel(logging.CRITICAL + 1)
        file_unavailable()


class Formatter(logging.Formatter):
    def __init__(self, service, *, structured=True, color=False):
        super().__init__()
        self.service = service
        self.structured = structured
        self.color = color

    def format(self, entry):
        stamp = (
            datetime.fromtimestamp(entry.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        level = entry.levelname
        payload = getattr(entry, "payload", {"event": "unstructured"})
        if self.structured:
            return json.dumps(
                {"time": stamp, "level": level, "service": self.service, **payload},
                separators=(",", ":"),
                allow_nan=False,
            )

        def tint(text, code):
            return f"\033[{code}m{text}\033[0m" if self.color else text

        fields = " ".join(
            f"{tint(k, '90')}={v}" for k, v in payload.items() if k not in ("event", "message")
        )
        title = payload.get("message", payload["event"])
        return " ".join(
            [
                tint(stamp, "90"),
                tint(f"{level:<8}", COLORS[level]),
                tint(self.service, "35;1"),
                tint(title, "1"),
                fields,
            ]
        ).rstrip()


def console_format(service, config, stream):
    tty = stream.isatty()
    color = config.indexer_log_color
    mode = config.indexer_log_format
    structured = mode == "json" or (mode == "auto" and not tty and color != "always")
    enabled = color == "always" or (color == "auto" and tty and os.getenv("TERM") != "dumb")
    return Formatter(service, structured=structured, color=enabled and "NO_COLOR" not in os.environ)


@contextmanager
def configured(service, config):
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(console_format(service, config, sys.stdout))
    handlers: list[logging.Handler] = [stream]
    previous = LOGGER.handlers, LOGGER.level, LOGGER.propagate
    access = logging.getLogger("uvicorn.access")
    previous_access = access.disabled
    if service == "api":
        # Uvicorn's standard access line contains the raw URL and query string.
        access.disabled = True
    LOGGER.handlers = handlers
    LOGGER.setLevel(config.indexer_log_level.upper())
    LOGGER.propagate = False
    try:
        if config.indexer_log_dir:
            try:
                folder = Path(config.indexer_log_dir)
                folder.mkdir(parents=True, exist_ok=True)
                file = ServiceFile(
                    folder / f"{service}-{os.getpid()}.jsonl",
                    maxBytes=8 * 1024 * 1024,
                    backupCount=3,
                    encoding="utf-8",
                )
                file.setFormatter(Formatter(service))
                handlers.append(file)
            except OSError:
                file_unavailable()
        yield
    finally:
        LOGGER.handlers, level, LOGGER.propagate = previous
        LOGGER.setLevel(level)
        if service == "api":
            access.disabled = previous_access
        for handler in handlers:
            handler.close()
