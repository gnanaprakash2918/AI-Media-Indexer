"""Local intake for a whole recording explicitly reviewed by the owner."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from indexer.media.probe import probe
from indexer.storage import store


def materialize(rev, path):
    backend = store()
    checksum = hashlib.sha256()
    with path.open("xb") as out:
        for offset in range(0, rev.size, 4 * 1024**2):
            chunk = backend.read_range(
                rev.object_ref, offset, min(rev.size, offset + 4 * 1024**2), rev.object_version
            )
            checksum.update(chunk)
            out.write(chunk)
    if checksum.hexdigest() != rev.content_digest:
        raise ValueError("Changed media")
    info = probe(path)
    info["streams"] = [
        s
        for s in info["streams"]
        if s["codec_type"] in ("audio", "video")
        and not s.get("disposition", {}).get("attached_pic")
    ]
    if not info["streams"] or info["duration_ms"] > 24 * 3600 * 1000:
        raise ValueError("No playable streams or duration exceeds one day")
    return info


def inspect_upload(rev):
    with TemporaryDirectory() as scratch:
        return materialize(rev, Path(scratch) / "source")
