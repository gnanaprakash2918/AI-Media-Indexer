"""Compare local aggregate replay measurements. Never submit requests or change traffic."""

import argparse
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Replay(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    replay_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    quality: float = Field(ge=0, le=1)
    p99_ms: float = Field(gt=0)
    cost: float = Field(ge=0)
    total_bytes: int = Field(gt=0)
    leaks: int = Field(ge=0)
    wrong_sources: int = Field(ge=0)
    lost_cores: int = Field(ge=0)
    skipped: int = Field(ge=0)
    rollback_verified: bool


def compare(reference, candidate):
    baseline, result = map(Replay.model_validate, (reference, candidate))
    if baseline.replay_digest != result.replay_digest:
        raise ValueError("Different replay scopes")
    failures = [
        field
        for field in ("leaks", "wrong_sources", "lost_cores", "skipped")
        if getattr(result, field) or getattr(baseline, field)
    ]
    if not result.rollback_verified:
        failures.append("rollback")
    if result.quality < baseline.quality:
        failures.append("quality")
    for field in ("p99_ms", "cost", "total_bytes"):
        if getattr(result, field) > getattr(baseline, field):
            failures.append(field)
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    failures = compare(*(json.loads(p.read_bytes()) for p in (args.reference, args.candidate)))
    print(
        json.dumps({"regressions": failures, "decision": "hold" if failures else "operator_review"})
    )
    raise SystemExit(int(bool(failures)))
