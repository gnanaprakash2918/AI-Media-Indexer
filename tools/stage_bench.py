"""Compare temporary frame storage with the old list on deterministic float32 data."""

import hashlib
import json
import struct
import time
import tracemalloc
from tempfile import SpooledTemporaryFile

from indexer.worker.staging import FrameStage


def measure(batches=2000):
    output = {}
    vector = struct.pack("<768f", 1, *([0] * 767))
    for name in ("list", "staged"):
        tracemalloc.start()
        with SpooledTemporaryFile(max_size=16 << 20) as file:
            start = time.perf_counter()
            data = [] if name == "list" else FrameStage(file)
            for i in range(batches):
                data.append(([1000 * (12 * i + n) for n in range(12)], vector * 12))
            evidence = hashlib.sha256()
            for _ in range(2):
                for times, payload in data:
                    evidence.update(struct.pack("<12q", *times))
                    evidence.update(payload)
            output[name] = {
                "seconds": round(time.perf_counter() - start, 4),
                "fingerprint": evidence.hexdigest(),
                "frames": batches * 12,
                "peak_python_bytes": tracemalloc.get_traced_memory()[1],
                "spool_bytes": file.tell(),
            }
        tracemalloc.stop()
        del data
    if output["list"]["fingerprint"] != output["staged"]["fingerprint"]:
        raise ValueError("Replayed samples differ")
    return output


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
