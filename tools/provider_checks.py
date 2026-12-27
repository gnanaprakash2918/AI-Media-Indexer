"""Repeatable checks on synthetic inputs, independent of deployment qualification."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from indexer.media.windows import cores
from indexer.providers import clips, local


def coverage(duration):
    """Check the actual partition iterators with no media access."""
    if not 0 < duration <= 432_000_000:
        raise ValueError("Choose a positive duration of at most 120 hours")
    partition = list(cores(duration))
    through = 0
    for i, row in enumerate(partition):
        if not (
            row.ordinal == i
            and row.start == through
            and 0 <= row.read_start <= row.start < row.end <= row.read_end <= duration
            and row.read_end - row.read_start <= 610_000
            and next(cores(duration, first=i), None) == row
        ):
            raise ValueError(f"Ownership or resume mismatch at core {i}")
        through = row.end
    if through != duration or next(cores(duration, first=len(partition)), None) is not None:
        raise ValueError("Incomplete partition")
    count = through = 0
    for start, end in clips.windows(duration):
        if not (
            start == count * clips.STRIDE
            and start <= through < end <= duration
            and end - start <= clips.WINDOW
        ):
            raise ValueError(f"Invalid clip coverage at {count}")
        count += 1
        through = end
    if through != duration:
        raise ValueError("Uncovered clip tail")
    return {
        "duration_ms": duration,
        "cores": len(partition),
        "clip_windows": count,
        "resume_points": len(partition) + 1,
        "max_read_ms": max(c.read_end - c.read_start for c in partition),
    }


def check(python, module, timeout):
    if not Path(python).is_file():
        return {"state": "unavailable"}
    try:
        result = subprocess.run(
            [str(python), "-m", module],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            check=True,
            timeout=timeout,
            capture_output=True,
            text=True,
        )
        # Only emit the synthetic measurements. Do not copy subprocess logs.
        records = []
        raw = result.stdout.strip()
        while raw:
            row, end = json.JSONDecoder().raw_decode(raw)
            records.append(row)
            raw = raw[end:].lstrip()
        if not records or not all(isinstance(row, dict) for row in records):
            raise ValueError("Missing measurements")
        if module == "tools.multimodal_bench" and not (
            records[0]["first"] == records[0]["cases"] > 0
        ):
            return {"state": "failed", "measurements": records}
        return {"state": "passed", "measurements": records}
    except subprocess.TimeoutExpired:
        return {"state": "timeout"}
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError):
        return {"state": "failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--installed",
        action="store_true",
        help="Also run installed processors on generated fixtures",
    )
    args = parser.parse_args()
    report = {"synthetic": True, "timeline": coverage(432_000_000)}
    if args.installed:
        from indexer.db.session import settings

        if (
            settings.profile != "fixture"
            or settings.auth_mode != "local"
            or settings.object_backend != "local"
        ):
            raise SystemExit("Use an isolated local fixture profile")
        results = {}
        for python, module in [
            (local.PYTHON, "tools.encoder_smoke"),
            (local.SPEECH_PYTHON, "tools.speech_smoke"),
            (sys.executable, "tools.event_bench"),
            (sys.executable, "tools.multimodal_bench"),
            (sys.executable, "tools.stage_bench"),
        ]:
            results[module] = check(python, module, 480)
        report["adapters"] = results
    print(json.dumps(report, indent=2))
    if args.installed and any(item["state"] != "passed" for item in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
