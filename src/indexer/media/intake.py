"""Local intake for a whole recording explicitly reviewed by the owner."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from indexer.media.probe import probe
from indexer.storage import store
from indexer.storage.local import Local, identity


def _download(backend, rev, path):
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


@contextmanager
def verified_source(backend, rev):
    """Check the immutable upload before reading and fence local consumers on return."""
    if not isinstance(backend, Local):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "source"
            _download(backend, rev, path)
            yield path, _metadata(path)
        return

    path = backend.path(rev.object_ref)
    expected = (rev.size, rev.object_version)
    if path.is_symlink() or backend.stat(rev.object_ref) != expected:
        raise ValueError("Changed media")
    with path.open("rb") as stream:
        if identity(os.fstat(stream.fileno())) != expected:
            raise ValueError("Changed media")
        if hashlib.file_digest(stream, "sha256").hexdigest() != rev.content_digest:
            raise ValueError("Changed media")
        if backend.stat(rev.object_ref) != expected:
            raise ValueError("Changed media")
        yield path, _metadata(path)
        # Never save a preview or approve an upload if the source changed during decoding.
        if (
            identity(os.fstat(stream.fileno())) != expected
            or backend.stat(rev.object_ref) != expected
        ):
            raise ValueError("Changed media")


def _metadata(path):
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
    with verified_source(store(), rev) as (_, info):
        return info
