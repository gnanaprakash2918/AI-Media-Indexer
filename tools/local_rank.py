"""Read one authorized batch at a time. Retain weights, never cache input samples."""

import base64
import json
import sys

from .gpu import setup
from .weights import check


def compare(model, request):
    import numpy as np
    from PIL import Image

    query = request["query"]
    samples = request["samples"]
    if request["channel"] == "image":
        pixels = [
            Image.frombytes("RGB", (320, 180), base64.b64decode(data, validate=True))
            for data in samples
        ]
        matrix = model.frames(pixels)
        vector = model.questions([query])[0]
    else:
        encoded = model.encode([query, *samples])
        matrix = np.stack([row[0] for row in encoded[1:]])
        vector = encoded[0][0]
    scores = matrix @ vector
    index = int(np.argmax(scores))
    return {"nearest": index, "score": float(scores[index])}


def main():
    handles = setup()
    from src.indexer.providers.onnx import BGE, Siglip

    owners = {}
    for line in sys.stdin.buffer:
        data = json.loads(line)
        key = data["channel"]
        if key not in owners:
            owners[key] = Siglip(check("image")) if key == "image" else BGE(check("text_index"))
        result = compare(owners[key], data)
        del data, line
        print(json.dumps(result, allow_nan=False), flush=True)
    for handle in handles:
        handle.close()


if __name__ == "__main__":
    main()
