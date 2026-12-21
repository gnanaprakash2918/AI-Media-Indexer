"""Process-local temporary storage for the two passes before fenced publication."""

import struct
from uuid import UUID

from indexer.media.boundaries import LEVELS


def read(file, size):
    raw = file.read(size)
    if len(raw) != size:
        raise ValueError("Truncated temporary stage")
    return raw


class FrameStage:
    def __init__(self, file):
        self.file = file
        self.count = 0
        self.batches = 0

    def __bool__(self):
        return self.count > 0

    def append(self, batch):
        times, raw = batch
        n = len(times)
        if not 1 <= n <= 12 or len(raw) != n * 768 * 4:
            raise ValueError("Invalid frame batch")
        self.file.write(struct.pack(f"<B{n}q", n, *times))
        self.file.write(raw)
        self.count += n
        self.batches += 1

    def __iter__(self):
        self.file.seek(0)
        for _ in range(self.batches):
            n = read(self.file, 1)[0]
            if not 1 <= n <= 12:
                raise ValueError("Invalid frame count")
            times = struct.unpack(f"<{n}q", read(self.file, n * 8))
            yield list(times), read(self.file, n * 768 * 4)


# For the navigation hierarchy, presentation milliseconds are the canonical
# ticks. Revision, continuity and segmentation version are common to every row.
ROW = struct.Struct("<Bqq16s16s")


class OutlineStage:
    def __init__(self, file):
        self.file = file
        self.count = 0
        self.common: dict = {}

    def __bool__(self):
        return self.count > 0

    def extend(self, rows):
        for row in rows:
            if not self.count:
                self.common = {
                    k: row[k] for k in ("revision_id", "continuity_id", "segmentation_version")
                }
            if (
                any(row[k] != value for k, value in self.common.items())
                or row["start_ms"] != row["start_pts"]
                or row["end_ms"] != row["end_pts"]
            ):
                raise ValueError("Inconsistent outline clock")
            parent = row["parent_id"]
            self.file.write(
                ROW.pack(
                    LEVELS.index(row["level"]),
                    row["start_ms"],
                    row["end_ms"],
                    row["id"].bytes,
                    parent.bytes if parent else bytes(16),
                )
            )
            self.count += 1

    def __iter__(self):
        self.file.seek(0)
        for _ in range(self.count):
            level, start, end, key, parent = ROW.unpack(read(self.file, ROW.size))
            yield {
                **self.common,
                "level": LEVELS[level],
                "start_ms": start,
                "end_ms": end,
                "start_pts": start,
                "end_pts": end,
                "id": UUID(bytes=key),
                "parent_id": UUID(bytes=parent) if parent != bytes(16) else None,
            }
