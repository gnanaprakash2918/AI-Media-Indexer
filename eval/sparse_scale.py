"""CPU-only streaming retrieval stress test. No database, embeddings or model."""

import argparse
import json
import time
from typing import NamedTuple

from indexer.search.sparse import CaptionBM25


class Cue(NamedTuple):
    id: int
    start_ms: int
    end_ms: int
    text: str
    language: str = "en"


def generated(count):
    for i in range(count - 1):
        if i % 10:
            line = f"Boarding ticket number {i}."
        else:
            line = f"The shuttle departs from terminal {i}."
        yield Cue(i, i * 1000, (i + 1) * 1000, line)
    yield Cue(
        count - 1, (count - 1) * 1000, count * 1000, "The harbor shuttle leaves from pier six."
    )


def probe(count: int):
    if count <= 0:
        raise ValueError("Supply a positive cue count")
    start = time.perf_counter()
    ranker = CaptionBM25("Where does the harbor shuttle depart?")
    ranker.add(1, "generated", count * 1000, generated(count))
    result = ranker.finish()
    rank = next((n for n, h in enumerate(result, 1) if h["id"] == count - 1), None)
    return {
        "cues": ranker.total,
        "rank": rank,
        "seconds": round(time.perf_counter() - start, 3),
        "retained_slots": sum(map(len, ranker.pools.values())),
        "slot_limit": ranker.limit * (len(ranker.terms) + 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cues", type=int, default=100_000)
    print(json.dumps(probe(parser.parse_args().cues), indent=2))
