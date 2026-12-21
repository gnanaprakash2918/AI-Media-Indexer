"""Local EdgeFace Base inference on aligned BGR crops. No vectors leave this process."""

import sys
from contextlib import redirect_stdout

import numpy as np

from tools.gpu import setup

MODEL = "edgeface_base.onnx"
THRESHOLD = 0.54
BATCH = 16


def prepare(crops):
    """Interleave an aligned observation and its reflection, both in RGB."""
    images = np.asarray(crops)
    if images.dtype != np.uint8 or images.shape != (len(crops), 112, 112, 3):
        raise ValueError("Invalid aligned crops")
    views = np.empty((len(crops) * 2, 3, 112, 112), dtype=np.float32)
    views[::2] = images[:, :, :, ::-1].transpose(0, 3, 1, 2)
    views[1::2] = views[::2, :, :, ::-1]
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


class EdgeFace:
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

    def embed(self, crops):
        if not 0 < len(crops) <= BATCH:
            raise ValueError("Invalid face batch")
        data = prepare(crops)
        name = self.session.get_inputs()[0].name
        try:
            embeddings = self.session.run(None, {name: data})[0]
        except Exception:
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise
            # Memory pressure must never switch to an incompatible embedding space.
            self.session = self._load(["CPUExecutionProvider"])
            embeddings = self.session.run(None, {name: data})[0]
        return combine(embeddings, len(crops))
