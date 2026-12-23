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


def picture(color):
    image = Image.new("RGB", (384, 256), "white")
    ImageDraw.Draw(image).rectangle((80, 32, 300, 224), fill=color)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=91)
    return base64.b64encode(out.getvalue()).decode()


async def main():
    if not clips.reranker_available():
        raise RuntimeError("Install and enable the local multimodal reranker")
    samples = {color: picture(color) for color in COLORS}
    elapsed = []
    wins = 0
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
                        "matches": {"frame": {"score": value}},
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
            multimodal.rescore(rows, selected, plan, *scores)
            wins += rows[0]["id"] == color
        print(
            json.dumps(
                {
                    "synthetic": True,
                    "cases": len(COLORS),
                    "first": wins,
                    "cold_ms": elapsed[0],
                    "warm_median_ms": statistics.median(elapsed[1:]),
                }
            )
        )
    finally:
        owner = clips.moments.model.process
        clips.moments.stop()
        if owner is not None:
            await owner.wait()


if __name__ == "__main__":
    asyncio.run(main())
