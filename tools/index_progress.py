"""Private progress channel for a single local provider process. No content or names."""

import os
import time
from pathlib import Path

_last = 0.0
_path = os.environ.get("INDEXER_PROGRESS_FILE")


def report(at_ms, count):
    global _last
    if _path and time.monotonic() - _last >= 1:
        _last = time.monotonic()
        try:
            Path(_path).write_text(f"{int(at_ms)} {int(count)}", encoding="ascii")
        except OSError:
            pass
