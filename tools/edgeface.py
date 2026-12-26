"""Local EdgeFace Base inference on aligned BGR crops. No vectors leave this process."""

import sys
from contextlib import redirect_stdout
from functools import cache
from typing import NamedTuple

import numpy as np

from tools.gpu import setup

MODEL = "edgeface_base.onnx"
THRESHOLD = 0.54
BATCH = 16


@cache
def illumination_filter():
    """Separable Gaussian blur on the fixed 112 px crop, with reflected borders."""
    offsets = np.arange(-56, 57)
    weights = np.exp(-0.5 * (offsets / 14) ** 2)
    weights /= weights.sum()
    # Fold the reflected border into the kernel once for all faces and batches.
    indices = np.pad(np.arange(112), 56, mode="reflect")
    kernel = np.zeros((112, 112), dtype=np.float32)
    for i, row in enumerate(kernel):
        np.add.at(row, indices[i : i + len(weights)], weights)
    return kernel


def balance_lighting(images):
    """Limit the effect of uneven illumination and color cast on the second view."""
    pixels = images.astype(np.float32)
    gray = 0.114 * pixels[..., 0] + 0.587 * pixels[..., 1] + 0.299 * pixels[..., 2]
    # Leave well-lit faces untouched. Correct only low exposure or strong
    # side-to-side shading, and never amplify an almost empty observation.
    left = gray[:, 30:88, 24:56].mean(axis=(1, 2))
    right = gray[:, 30:88, 56:88].mean(axis=(1, 2))
    level = (left + right) / 2
    needs = (level >= 8) & (
        (level < 90) | (np.minimum(left, right) < 0.62 * np.maximum(left, right))
    )
    if not needs.any():
        return images
    pixels = pixels[needs]
    kernel = illumination_filter()
    illumination = kernel @ gray[needs] @ kernel.T
    # Estimate color on the aligned interior rather than the background.
    mean = pixels[:, 30:88, 24:88].mean(axis=(1, 2), keepdims=True)
    neutral = np.clip(mean.mean(axis=-1, keepdims=True) / np.maximum(mean, 8), 0.72, 1.48)
    gain = np.clip((120 / (illumination[..., None] + 7)) ** 0.7, 0.78, 3.1)
    corrected = np.clip(pixels * gain * neutral, 0, 255)
    result = images.copy()
    result[needs] = corrected.astype(np.uint8)
    return result


class LightingPair(NamedTuple):
    original: np.ndarray | None
    balanced: np.ndarray | None


def prepare(crops, *, balance=True):
    """Interleave an aligned observation and its light-balanced reflection in RGB."""
    images = np.asarray(crops)
    if images.dtype != np.uint8 or images.shape != (len(crops), 112, 112, 3):
        raise ValueError("Invalid aligned crops")
    views = np.empty((len(crops) * 2, 3, 112, 112), dtype=np.float32)
    views[::2] = images[:, :, :, ::-1].transpose(0, 3, 1, 2)
    reflected = balance_lighting(images) if balance else images
    views[1::2] = reflected[:, :, ::-1, ::-1].transpose(0, 3, 1, 2)
    views -= 127.5
    views /= 127.5
    return views


def combine(outputs, count):
    """One vote per measured face, regardless of the number of augmentations."""
    vectors = np.asarray(outputs, dtype=np.float32)
    if vectors.shape != (count * 2, 512):
        raise ValueError("Unexpected EdgeFace output shape")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    good = np.isfinite(norms) & (norms > 1e-6)
    unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=good)
    pooled = unit[::2] + unit[1::2]
    lengths = np.linalg.norm(pooled, axis=1)
    return [
        vector / length if valid and length > 1e-6 else None
        for vector, length, valid in zip(
            pooled, lengths, good.reshape(count, 2).all(axis=1), strict=True
        )
    ]


class OnnxModel:
    def __init__(self, path):
        self.dlls = setup()
        import onnxruntime as ort

        self.path = str(path)
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 3
        self.options.log_severity_level = 3
        self.session = None
        # The subprocess reserves stdout for its one JSON response.
        with redirect_stdout(sys.stderr):
            if "CUDAExecutionProvider" in ort.get_available_providers():
                try:
                    ort.preload_dlls(directory="")
                    self.session = self._load(
                        [
                            (
                                "CUDAExecutionProvider",
                                {
                                    "arena_extend_strategy": "kSameAsRequested",
                                    "use_tf32": "0",
                                    "cudnn_conv_algo_search": "HEURISTIC",
                                },
                            ),
                            "CPUExecutionProvider",
                        ]
                    )
                except (OSError, RuntimeError):
                    pass
            if self.session is None:
                self.session = self._load(["CPUExecutionProvider"])

    def _load(self, providers):
        import onnxruntime as ort

        model = ort.InferenceSession(self.path, sess_options=self.options, providers=providers)
        model.disable_fallback()
        return model

    def outputs(self, data):
        name = self.session.get_inputs()[0].name
        try:
            embeddings = self.session.run(None, {name: data})
        except Exception:
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise
            # Memory pressure must never switch to an incompatible embedding space.
            self.session = self._load(["CPUExecutionProvider"])
            embeddings = self.session.run(None, {name: data})
        return embeddings


class EdgeFace(OnnxModel):
    def _infer(self, data):
        return np.asarray(self.outputs(data)[0])

    def embed(self, crops):
        if not 1 <= len(crops) <= BATCH:
            raise ValueError("Invalid face batch")
        return combine(self._infer(prepare(crops, balance=False)), len(crops))

    def embed_views(self, crops):
        """Keep the original comparison and retry just the affected reflections."""
        if not 1 <= len(crops) <= BATCH:
            raise ValueError("Invalid face batch")
        data = prepare(crops, balance=False)
        raw = self._infer(data)
        original = combine(raw, len(crops))
        adjusted = list(original)
        mirrors = prepare(crops)[1::2]
        changed = np.flatnonzero(np.any(mirrors != data[1::2], axis=(1, 2, 3)))
        if len(changed):
            extra = self._infer(np.ascontiguousarray(mirrors[changed]))
            if extra.shape != (len(changed), 512):
                raise ValueError("Unexpected reflection count")
            paired = np.stack([raw[2 * changed], extra], axis=1).reshape(-1, 512)
            for i, vector in zip(changed, combine(paired, len(changed)), strict=True):
                if original[i] is not None and vector is not None:
                    adjusted[i] = vector
        return [LightingPair(*pair) for pair in zip(original, adjusted, strict=True)]
