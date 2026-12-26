"""Exercise the installed local reranker on invented captions and frame scores."""

import asyncio
import json
import statistics
import time
from types import SimpleNamespace

from indexer.providers import local
from indexer.search import explain
from indexer.search.intent import media_intent
from indexer.search.moments import combine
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


VISUAL = [
    ("lifting a cup", "Now put the cup down on the table.", "It's nine thirty."),
    ("red train entering the station", "The station closed to all trains.", "Five minutes later."),
    ("a dog jumps over a fence", "My dog is hiding under the fence.", "Nothing happened."),
    ("playing the guitar", "He had a guitar lesson last week.", "Thanks for watching."),
    ("opening the blue suitcase", "That blue suitcase has been missing.", "The next one."),
    ("cutting an apple with a knife", "Do not cut the apple.", "Hello everyone."),
]


async def visual_wins(*, captioned):
    # The intended frame stands out within this query. Twelve incidental
    # frame/caption pairs precede it in the unweighted fusion list.
    frames = [(i * 10000, 0.057 - i * 0.0004) for i in range(12)] + [(120000, 0.158)]
    wins = 0
    for query, other, incidental in VISUAL:
        lines = [
            other,
            "Wait a minute.",
            "Good morning.",
            "Only one left.",
            "Now we begin.",
            "Look at that.",
            "It's almost time.",
            "Which one?",
            "No idea.",
            "Yes, we can.",
            "Nothing else.",
            "Back to the studio.",
        ]
        if captioned:
            lines.append(incidental)
        cues = [
            SimpleNamespace(start_ms=i * 10000, end_ms=i * 10000 + 5000, text=line, language="en")
            for i, line in enumerate(lines)
        ]
        texts = [(i * 10000, 0.50 - i * 0.004) for i in range(len(lines))]
        plan = media_intent(query)
        rows = combine([("test", "test", 135000, cues, frames, texts)], limit=20, focus=plan.focus)
        for row in rows:
            row["explanation"] = explain.combined(row)
        results = await rerank(plan.speech, rows)
        if any("logit" not in r["explanation"]["rerank"] for r in results if r["excerpt"]):
            raise ValueError("Missing neural scores")
        wins += results[0]["start_ms"] == 120000
    return wins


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
                    "visual_queries": len(VISUAL),
                    "silent_first": await visual_wins(captioned=False),
                    "captioned_first": await visual_wins(captioned=True),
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
