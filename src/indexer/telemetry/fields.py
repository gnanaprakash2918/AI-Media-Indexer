"""Closed event schema. Never stringify arbitrary values, errors or request objects."""

from types import FunctionType
from uuid import UUID

EVENTS = frozenset(
    [
        "service.ready",
        "service.stopping",
        "service.failed",
        "service.log_unavailable",
        "http.start",
        "http.open",
        "http.complete",
        "http.cancelled",
        "http.failed",
        "dependency.check",
        "dependency.failed",
        "operation.start",
        "operation.end",
        "operation.failed",
        "operation.cancelled",
        "database.slow",
        "database.failed",
        "database.cancelled",
        "job.queued",
        "job.receipt",
        "job.duplicate",
        "job.claimed",
        "job.reclaimed",
        "job.started",
        "job.measured",
        "job.preparing",
        "job.analyzing",
        "job.saving",
        "job.embedding",
        "job.frames",
        "job.clips",
        "job.timeline",
        "job.publishing",
        "job.progress",
        "job.committed",
        "job.failed",
        "job.retry",
        "job.cancelled",
        "job.control",
        "lease.renewed",
        "lease.invalidated",
        "meter.failed",
        "generation.published",
        "policy.changed",
        "grouping.started",
        "grouping.complete",
        "grouping.unavailable",
        "job.clustering",
        "track.corrected",
        "track.group_removed",
        "recording.deleted",
        "purge.scheduled",
        "purge.retry",
        "purge.complete",
        "mask.progress",
        "mask.complete",
        "provider.start",
        "provider.batch",
        "job.indexed",
        "provider.stop",
        "provider.failed",
        "provider.fallback",
        "search.fused",
        "search.reranked",
        "search.joint",
        "search.complete",
        "agent.step",
        "agent.complete",
        "upload.started",
        "upload.chunk",
        "upload.assembled",
        "upload.approved",
    ]
)

VALUES = {
    "stage": """subtitle probe publish speech sample export object face voice sound ocr scene
                mask transcribe playback reindex frames embeddings fixture""",
    "outcome": """success failed denied retry cancelled expired partial empty complete committed
                  grounded insufficient insufficient_evidence supported focus rewrite matches end lost cut gap limit skipped unsupported""",
    "action": "pause resume cancel retry",
    "unit": "frames clips samples embeddings items events cues turns bytes",
    "method": "GET POST PUT PATCH DELETE HEAD OPTIONS",
    "dependency": "database storage vectors providers",
    "provider": "encoders image text_index reranker verifier speech mask ocr face voice sound object scene",
    "mode": "question questions frames text_vectors image subtitle compare fast accurate exhaustive",
    "lane": "cpu primary",
    "strategy": "hybrid caption visual literal paired track sequence clarify compound",
    "tool": "plan retrieve context correct verify cite expand select check",
    "reason": "disabled language no_text unavailable timeout invalid capacity process",
    "backend": "s3 local",
    "profile": "fixture base plus live",
}
ALLOWED = {key: frozenset(options.split()) for key, options in VALUES.items()}
IDS = ("request_id", "job_id", "parent_job_id", "parent_attempt_id", "attempt_id", "generation_id")
SIGNALS = (
    "frame",
    "transcript",
    "keyword",
    "bm25",
    "ocr",
    "face",
    "voice",
    "sound",
    "object",
    "mask",
)
GAPS = (
    "visual",
    "multilingual",
    "unindexed transcript cues",
    "limited",
    "unindexed",
    "verifier",
    "rewrite",
    "clarify",
    "conflict",
    "empty",
)
COUNTERS = frozenset(
    [
        "status",
        "elapsed_ms",
        "bytes_sent",
        "bytes_received",
        "count",
        "position",
        "total",
        "attempt",
        "queue_ms",
        "delay_ms",
        "workers",
        "db_queries",
        "db_ms",
        "policy_checks",
        "denials",
        "frames",
        "cues",
        "videos",
        "candidates",
        "results",
        "channels",
        "missing",
        "unindexed",
        "neural",
        "changed",
        "batches",
        "rows",
        "exit_code",
    ]
)


def record(**fields):
    result: dict = {}
    for key, value in fields.items():
        if key in IDS and isinstance(value, (UUID, str)):
            try:
                result[key] = str(UUID(str(value)))
            except ValueError:
                pass
        elif key in ALLOWED:
            if type(value) is str and value in ALLOWED[key]:
                result[key] = value
        elif key in COUNTERS and type(value) in (int, float) and 0 <= value <= 10**16:
            result[key] = round(value, 2)
        elif key == "hits" and type(value) is dict:
            result[key] = {
                name: value[name]
                for name in SIGNALS
                if type(value.get(name)) is int and 0 < value[name] <= 10**9
            }
        elif key == "gaps" and type(value) in (set, list, tuple) and value:
            result[key] = [gap for gap in GAPS if gap in value]
        elif key == "operation" and isinstance(value, FunctionType):
            module = value.__module__
            if module.startswith("indexer.") and value.__name__.isidentifier():
                result[key] = module.removeprefix("indexer.") + "." + value.__name__
        elif key == "error" and isinstance(value, BaseException):
            while isinstance(value, BaseExceptionGroup):
                value = value.exceptions[0]
            # Exception messages, tracebacks, SQL parameters and filesystem paths
            # can all contain private evidence. Use a category and code site only.
            cls = type(value)
            trusted = {
                "builtins",
                "asyncio",
                "subprocess",
                "indexer",
                "sqlalchemy",
                "httpx",
                "asyncpg",
                "botocore",
                "pydantic_core",
                "fastapi",
                "starlette",
            }
            result[key] = (
                cls.__name__ if cls.__module__.split(".")[0] in trusted else "ExternalError"
            )
            tb = value.__traceback__
            while tb:
                module = tb.tb_frame.f_globals.get("__name__", "")
                if module.startswith("indexer."):
                    result["site"] = f"{module.removeprefix('indexer.')}:{tb.tb_lineno}"
                tb = tb.tb_next
    return result
