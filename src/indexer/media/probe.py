import json
import subprocess
from decimal import ROUND_CEILING, Decimal

from indexer.telemetry import tracked


@tracked
def probe(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,wav,mp3",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        timeout=15,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError("Unsupported media")
    info = json.loads(result.stdout)
    streams = info["streams"]
    if not 1 <= len(streams) <= 32 or "duration" not in info["format"]:
        raise ValueError("Invalid streams")
    ms = int((Decimal(info["format"]["duration"]) * 1000).to_integral_value(rounding=ROUND_CEILING))
    if ms <= 0:
        raise ValueError("Invalid duration")
    return {"streams": streams, "duration_ms": ms}
