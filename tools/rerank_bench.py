"""Exercise the installed local reranker on invented English captions only."""

import asyncio
import json
import statistics
import time

from indexer.providers import local
from indexer.search.rerank import rerank

CASES = [
    (
        "What color is the bowling ball?",
        "Green pants and a bowling ball.",
        "The bowling ball is red.",
    ),
    (
        "Where is the ferry leaving from?",
        "The ferry is running late.",
        "The ferry departs from Pier Nine.",
    ),
    (
        "When will the museum open?",
        "This museum has a lovely garden.",
        "The museum opens at ten o'clock.",
    ),
    (
        "Who scored the winning goal?",
        "The crowd celebrated the goal.",
        "The winning goal was scored by Mina.",
    ),
]


EXTRA = [
    (
        "Why did the match stop?",
        "They watched the match at home.",
        "The game was suspended because of lightning.",
    ),
    ("How many pins fell?", "He looked at the bowling pins.", "He knocked down all ten pins."),
    (
        "What did they put in the soup?",
        "The soup needs to simmer.",
        "She added fresh ginger to the soup.",
    ),
    ("Where did the bus arrive?", "We waited for the bus.", "The bus arrived at the town square."),
]


async def main():
    if not local.enabled("reranker"):
        raise ValueError("Install the local reranker and enable local retrieval")
    elapsed = []
    wins = []
    try:
        for query, other, answer in CASES + EXTRA:
            passages = [other, answer]
            rows = [
                {
                    "excerpt": text,
                    "explanation": {},
                    "rank_score": 1 / (61 + i),
                    "matches": {"transcript": {"rank": i + 1, "score": 0.51}},
                }
                for i, text in enumerate(passages)
            ]
            start = time.perf_counter()
            result = await rerank(query, rows)
            elapsed.append(round(1000 * (time.perf_counter() - start), 2))
            if any(r["explanation"]["rerank"]["method"] != "minilm" for r in result):
                raise ValueError("Missing neural scores")
            wins.append(int(result[0]["excerpt"] == answer))
        samples = [
            {
                "excerpt": f"Passenger {i} waited for the train from Delhi to Mumbai.",
                "explanation": {},
            }
            for i in range(20)
        ]
        batches = []
        for _ in range(10):
            start = time.perf_counter()
            result = await rerank("Who was waiting for a train?", samples)
            batches.append((time.perf_counter() - start) * 1000)
            if any(r["explanation"]["rerank"]["method"] != "minilm" for r in result):
                raise ValueError("Missing neural scores")
        print(
            json.dumps(
                {
                    "synthetic": True,
                    "pairs": len(CASES + EXTRA),
                    "development": sum(wins[: len(CASES)]),
                    "additional": sum(wins[len(CASES) :]),
                    "cold_pair_ms": elapsed[0],
                    "warm_20_p50_ms": round(statistics.median(batches), 2),
                    "warm_20_max_ms": round(max(batches), 2),
                }
            )
        )
    finally:
        owner = local._process
        local.stop()
        if owner is not None:
            await owner.communicate()


if __name__ == "__main__":
    asyncio.run(main())
