"""Structured events with a closed set of fields and values."""

from uuid import UUID


def record(**fields):
    result = {}
    for key in ("request_id", "job_id", "attempt_id", "generation_id"):
        try:
            result[key] = str(UUID(str(fields.get(key))))
        except ValueError:
            continue
    if fields.get("stage") in {"subtitle", "probe", "publish", "speech", "sample", "export"}:
        result["stage"] = fields["stage"]
    if fields.get("outcome") in {"success", "failed", "denied", "retry"}:
        result["outcome"] = fields["outcome"]
    return result
