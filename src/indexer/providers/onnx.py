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
    # A character budget cannot guarantee a token budget. Each overflow
    # carries the tokenizer's own overlap, padding and special tokens.
    windows = [(i, w) for i, e in enumerate(encodings) for w in (e, *e.overflowing)]
    if len(encodings) != len(texts) or any(len(w.ids) > limit for _, w in windows):
        raise ValueError("Invalid token windows")
    return {
        "owners": [i for i, _ in windows],
        "input_ids": np.asarray([e.ids for _, e in windows], dtype=np.int64),
        "attention_mask": np.asarray([e.attention_mask for _, e in windows], dtype=np.int64),
    }


def encode_windows(model, batch, count, dimension, *, with_sparse=False):
    owners = batch["owners"]
    totals = np.zeros((count, dimension), dtype=np.float32)
    weights: list[dict[int, float]] = [{} for _ in range(count)]
    for start in range(0, len(owners), 16):
        group = owners[start : start + 16]
        ids = batch["input_ids"][start : start + 16]
        inputs = {"input_ids": ids}
        outputs = ["pooler_output"]
        if with_sparse:
            inputs["attention_mask"] = batch["attention_mask"][start : start + 16]
            outputs = ["dense_vecs", "sparse_vecs"]
        result = model.run(outputs, inputs)
        dense = unit(result[0], len(group), dimension)
        if len(owners) == count:
            totals = dense
        else:
            np.add.at(totals, group, dense)
        if with_sparse:
            for i, row, ws in zip(group, ids, result[1], strict=True):
                for token, value in sparse(row, ws[:, 0]).items():
                    weights[i][token] = max(weights[i].get(token, 0.0), value)
    return (unit(totals, count, dimension) if len(owners) > count else totals), weights


class BGE:
    def __init__(self, root):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512, stride=48)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.model = session(root / "model.onnx")

    def encode(self, texts):
        distinct = list(dict.fromkeys(texts))
        batch = tokens(self.tokenizer, distinct, 512)
        vectors, weights = encode_windows(self.model, batch, len(distinct), 1024, with_sparse=True)
        rows = {t: (vec, ws) for t, vec, ws in zip(distinct, vectors, weights, strict=True)}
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
        tokenizer.enable_truncation(max_length=64, stride=8)
        tokenizer.enable_padding(length=64, pad_id=0, pad_token="<pad>")
        return tokenizer, session(self.root / "onnx/text_model_fp16.onnx")

    def questions(self, texts):
        tokenizer, model = self.question_encoder
        batch = tokens(tokenizer, [t.lower() for t in texts], 64)
        return encode_windows(model, batch, len(texts), 768)[0]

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
