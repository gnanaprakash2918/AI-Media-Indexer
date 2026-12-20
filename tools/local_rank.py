"""Read one authorized batch at a time. Retain weights, never cache input samples."""

import base64
import json
import subprocess
import sys

from .gpu import setup
from .weights import check


def compare(model, request):
    import numpy as np
    from PIL import Image

    query = request.get("query")
    if request.get("operation") == "questions":
        texts = request["queries"]
        if not 1 <= len(texts) <= 8 or not all(0 < len(t) <= 420 for t in texts):
            raise ValueError("Invalid visual clauses")
        return {
            "vectors": base64.b64encode(model.questions(texts).astype("<f4").tobytes()).decode()
        }
    if request.get("operation") == "question":
        return {
            "vectors": base64.b64encode(model.questions([query]).astype("<f4").tobytes()).decode()
        }
    samples = request["samples"]
    if request["channel"] == "image":
        pixels = [
            Image.frombytes("RGB", (320, 180), base64.b64decode(data, validate=True))
            for data in samples
        ]
        matrix = model.frames(pixels)
        if request.get("operation") == "frames":
            return {"vectors": base64.b64encode(matrix.astype("<f4").tobytes()).decode()}
        vector = model.questions([query])[0]
    else:
        if request.get("operation") == "text_vectors":
            vectors = np.stack([row[0] for row in model.encode(samples)])
            return {"vectors": base64.b64encode(vectors.astype("<f4").tobytes()).decode()}
        encoded = model.encode([query, *samples])
        matrix = np.stack([row[0] for row in encoded[1:]])
        vector = encoded[0][0]
    scores = matrix @ vector
    index = int(np.argmax(scores))
    return {"nearest": index, "score": float(scores[index])}


def free_memory():
    try:
        return int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1,
                stderr=subprocess.DEVNULL,
            )
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def make_room(owners, channel, free_mib):
    # Reserve headroom for activations and other applications. Fail closed to
    # single-model residency when the driver cannot report available memory.
    if free_mib < (2400 if channel == "image" else 3840):
        owners.clear()


def main():
    handles = setup()

    owners = {}
    reranker = None
    for line in sys.stdin.buffer:
        data = json.loads(line)
        key = data["channel"]
        if key == "reranker":
            from .local_rerank import MiniLM

            if reranker is None:
                reranker = MiniLM(check("reranker"))
            result = {"scores": reranker.score(data["query"], data["passages"])}
        else:
            result = encode(owners, key, data)
        del data, line
        print(json.dumps(result, allow_nan=False), flush=True)
        del result
    for handle in handles:
        handle.close()


def encode(owners, key, data):
    from src.indexer.providers.onnx import BGE, Siglip

    if key not in owners:
        if owners:
            make_room(owners, key, free_memory())
        owners[key] = Siglip(check("image")) if key == "image" else BGE(check("text_index"))
    return compare(owners[key], data)


if __name__ == "__main__":
    main()
