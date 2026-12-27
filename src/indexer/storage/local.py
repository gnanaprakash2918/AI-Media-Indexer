import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from indexer.telemetry import tracked

from .base import bounds, new_key, validate


def identity(info):
    return info.st_size, f"{info.st_ino}-{info.st_size}-{info.st_mtime_ns}"


class Local:
    def __init__(self, root: Path):
        self.root = root

    def path(self, key):
        return self.root / validate(key)

    @contextmanager
    def stage_writer(self, key):
        """Write a reserved object once. Only complete, synced files can be promoted."""
        target = self.path(validate(key, "stage"))
        target.parent.mkdir(exist_ok=True, parents=True)
        out = target.open("xb")
        try:
            with out:
                yield out
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            target.unlink(missing_ok=True)
            raise

    @tracked
    def put_staged(self, stream, *, key=None):
        key = new_key() if key is None else key
        with self.stage_writer(key) as out:
            shutil.copyfileobj(stream, out, 1024**2)
        return key

    @tracked
    def promote(self, key, kind="derived", *, target=None):
        target = new_key(kind) if target is None else validate(target, kind)
        dest = self.path(target)
        dest.parent.mkdir(exist_ok=True, parents=True)
        self.path(validate(key, "stage")).rename(dest)
        return target

    @tracked
    def stat(self, key):
        return identity(self.path(key).stat())

    @tracked
    def exists(self, key):
        return self.path(key).is_file()

    @tracked
    def read_range(self, key, start, end, version):
        with self.path(key).open("rb") as data:
            size, actual = identity(os.fstat(data.fileno()))
            bounds(start, end, size)
            if version != actual:
                raise ValueError("Stale version")
            data.seek(start)
            result = data.read(end - start)
            if len(result) != end - start or identity(os.fstat(data.fileno()))[1] != version:
                raise ValueError("Incomplete read")
            return result

    @tracked
    def delete_derivative(self, key):
        self.path(validate(key, "derived")).unlink(missing_ok=True)
