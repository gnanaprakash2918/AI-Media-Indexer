"""Run the Fast comparison on generated frames with misleading invented captions."""

import asyncio
import base64
import io
import json
import statistics
import time

from PIL import Image, ImageDraw

from indexer.providers import clips
from indexer.search import multimodal
from indexer.search.intent import media_intent

COLORS = ["red", "blue", "green", "yellow"]


def picture(color, bounds=(80, 32, 300, 224)):
    image = Image.new("RGB", (384, 256), "white")
    ImageDraw.Draw(image).rectangle(bounds, fill=color)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=91)
    return base64.b64encode(out.getvalue()).decode()


async def direction_controls():
    """Same pixels in reverse order. Report every miss and tie."""
    wins = ties = 0
    axes = [
        ("left", "right", [(x, 94) for x in (12, 110, 208, 306)]),
        ("top", "bottom", [(158, y) for y in (4, 64, 124, 184)]),
    ]
    for start, end, points in axes:
        frames = [picture("blue", (x, y, x + 64, y + 64)) for x, y in points]
        sequences = [frames, list(reversed(frames))]
        for expected, (a, b) in enumerate(((start, end), (end, start))):
            query = f"A blue square moving from {a} to {b}"
            scores, _ = await clips.moments.compare(query, query, [], [], sequences=sequences)
            wins += scores[expected] > scores[1 - expected]
            ties += scores[0] == scores[1]
    return {"queries": len(axes) * 2, "correct": wins, "ties": ties}


async def transition_controls():
    """Probe additional state changes independently of the direction controls."""
    changes = [
        (
            [picture("red", (192 - r, 128 - r, 192 + r, 128 + r)) for r in (20, 40, 65, 100)],
            "A red square grows larger",
            "A red square shrinks",
        ),
        (
            [picture(color) for color in ("green", "green", "yellow", "yellow")],
            "A green square turns yellow",
            "A yellow square turns green",
        ),
    ]
    wins = ties = 0
    for frames, forward, backward in changes:
        sequences = [frames, list(reversed(frames))]
        for expected, query in enumerate((forward, backward)):
            scores, _ = await clips.moments.compare(query, query, [], [], sequences=sequences)
            wins += scores[expected] > scores[1 - expected]
            ties += scores[0] == scores[1]
    return {"queries": len(changes) * 2, "correct": wins, "ties": ties}


async def main():
    if not clips.reranker_available():
        raise RuntimeError("Install and enable the local multimodal reranker")
    samples = {color: picture(color) for color in COLORS}
    elapsed = []
    wins = visual_wins = context_wins = 0
    try:
        for i, color in enumerate(COLORS):
            order = COLORS[i + 1 :] + COLORS[: i + 1]
            query = f"a visible {color} square"
            plan = media_intent(query)
            rows = []
            for j, key in enumerate(order):
                value = 0.6 - j * 0.015
                rows.append(
                    {
                        "id": key,
                        "video_id": key,
                        "matches": {"frame": {"score": value, "at": 0}},
                        "excerpt": f"There is a {color} square." if not j else None,
                        "explanation": {
                            "confidence": 1,
                            "rerank": {"score": value, "contributions": {"frame": value}},
                        },
                    }
                )
            selected = multimodal.contenders(rows)
            before = time.perf_counter()
            scores = await clips.moments.compare(
                query,
                plan.visual,
                [samples[r["id"]] for r in selected],
                [multimodal.context(r) for r in selected],
            )
            elapsed.append(round(1000 * (time.perf_counter() - before), 1))
            joint = scores[1]
            context_wins += selected[joint.index(max(joint))]["id"] == color
            multimodal.rescore(rows, selected, plan, *scores)
            wins += rows[0]["id"] == color
            # The visual-only path uses the same first pass without context.
            visual = multimodal.contenders(selected, visual=True)
            multimodal.order_visual(rows, visual, scores[0])
            visual_wins += rows[0]["id"] == color
        print(
            json.dumps(
                {
                    "synthetic": True,
                    "cases": len(COLORS),
                    "first": wins,
                    "visual_first": visual_wins,
                    "misleading_context_first_correct": context_wins,
                    "motion_direction": await direction_controls(),
                    "state_changes": await transition_controls(),
                    "cold_ms": elapsed[0],
                    "warm_median_ms": statistics.median(elapsed[1:]),
                }
            )
        )
    finally:
        await clips.moments.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
