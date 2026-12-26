"""Bounded, local CUDA inference for one pinned embedding space at a time."""

from functools import cached_property
from pathlib import Path

import numpy as np


def unit(values, count, dimension):
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (count, dimension) or not np.isfinite(values).all():
        raise ValueError("Invalid embedding batch")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("Invalid norm")
    return values / norms


def sparse(ids, weights):
    result: dict[int, float] = {}
    for token, score in zip(ids, weights, strict=True):
        if not np.isfinite(score):
            raise ValueError("Invalid token weight")
        if token not in (0, 1, 2, 3) and score > 0:
            result[int(token)] = max(result.get(token, 0.0), float(score))
    return result


def session(path: Path):
    import onnxruntime as ort

    ort.preload_dlls(directory="")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=[
            (
                "CUDAExecutionProvider",
                {"arena_extend_strategy": "kSameAsRequested", "use_tf32": "0"},
            )
        ],
    )
    if model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider failed to initialize")
    model.disable_fallback()
    return model


def tokens(tokenizer, texts, limit):
    if not 0 < len(texts) <= 16 or any(not t.strip() or len(t) > 8192 for t in texts):
        raise ValueError("Empty or oversized input")
    encodings = tokenizer.encode_batch(texts)
    if any(len(e.ids) > limit or e.overflowing for e in encodings):
        raise ValueError("Split text before encoding")
    return {
        "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.asarray([e.attention_mask for e in encodings], dtype=np.int64),
    }


class BGE:
    def __init__(self, root):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.model = session(root / "model.onnx")

    def encode(self, texts):
        distinct = list(dict.fromkeys(texts))
        batch = tokens(self.tokenizer, distinct, 512)
        dense, weights = self.model.run(["dense_vecs", "sparse_vecs"], batch)
        vectors = unit(dense, len(distinct), 1024)
        rows = {
            t: (vec, sparse(ids, ws[:, 0]))
            for t, vec, ids, ws in zip(distinct, vectors, batch["input_ids"], weights, strict=True)
        }
        return [rows[text] for text in texts]


class Siglip:
    def __init__(self, root):
        self.root = root

    @cached_property
    def vision(self):
        # Searching indexed frames needs only the query tower.
        return session(self.root / "onnx/vision_model_fp16.onnx")

    @cached_property
    def question_encoder(self):
        # A frame-indexing job never needs the tokenizer or the text tower.
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
        return tokenizer, session(self.root / "onnx/text_model_fp16.onnx")

    def questions(self, texts):
        tokenizer, model = self.question_encoder
        batch = tokens(tokenizer, [t.lower() for t in texts], 64)
        result = model.run(["pooler_output"], {"input_ids": batch["input_ids"]})[0]
        return unit(result, len(texts), 768)

    def frames(self, images):
        from PIL import Image

        if not 0 < len(images) <= 16:
            raise ValueError("Invalid batch")
        pixels = np.stack(
            [
                np.asarray(
                    image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                for image in images
            ]
        )
        tensor = np.ascontiguousarray((pixels / 127.5 - 1).transpose(0, 3, 1, 2))
        result = self.vision.run(["pooler_output"], {"pixel_values": tensor})[0]
        return unit(result, len(images), 768)
