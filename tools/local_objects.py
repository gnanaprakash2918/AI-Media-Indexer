"""YOLOX-S inference on upright BGR samples, returning COCO indices and display boxes."""

import os

import numpy as np

from tools.edgeface import OnnxModel
from tools.gpu import free_memory
from tools.track_models import BASE


def accelerator(duration_ms):
    # Keep short windows on OpenCV. A cold CUDA session can cost more than
    # processing the few distinct pictures in a short clip.
    if duration_ms < 10000 or os.getenv("INDEXER_OBJECT_CPU") == "1" or free_memory() < 2400:
        return None
    try:
        model = OnnxModel(BASE / "yolox.onnx")
    except (ImportError, OSError, RuntimeError):
        return None
    return model if model.session.get_providers()[0] == "CUDAExecutionProvider" else None


class Detector:
    def __init__(self, duration_ms=0):
        import cv2

        self.runtime = accelerator(duration_ms)
        if self.runtime is None:
            self.net = cv2.dnn.readNet(str(BASE / "yolox.onnx"))
        grids = []
        for stride in (8, 16, 32):
            n = 640 // stride
            y, x = np.mgrid[:n, :n]
            grids.append(np.stack([x, y, np.full_like(x, stride)], axis=-1).reshape(-1, 3))
        self.grid = np.vstack(grids)
        self.previous = None
        self.boxes = []

    def detect(self, image):
        import cv2

        if self.previous is not None and np.array_equal(image, self.previous):
            return self.boxes
        self.previous = image
        h, w = image.shape[:2]
        scale = 640 / max(w, h)
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:height, :width] = cv2.resize(image, (width, height))
        blob = cv2.dnn.blobFromImage(canvas)
        if self.runtime is None:
            self.net.setInput(blob)
            out = self.net.forward()[0]
        else:
            # OnnxModel retries the same FP32 weights on CPU if CUDA runs out
            # of memory. Share all preprocessing, thresholds and NMS.
            out = self.runtime.outputs(blob)[0][0]
        if out.shape != (8400, 85) or not np.isfinite(out).all():
            raise ValueError("Unexpected detector output")
        scores = out[:, 4] * out[:, 5:].max(axis=1)
        indices = np.flatnonzero(scores >= 0.45)
        self.boxes = []
        if not len(indices):
            return []
        pred, grid = out[indices], self.grid[indices]
        labels = pred[:, 5:].argmax(axis=1)
        centers = (pred[:, :2] + grid[:, :2]) * grid[:, 2:]
        sizes = np.exp(pred[:, 2:4]) * grid[:, 2:]
        corners = centers - sizes / 2
        xywh = np.column_stack([corners, sizes]).tolist()
        keep = cv2.dnn.NMSBoxesBatched(xywh, scores[indices].tolist(), labels.tolist(), 0.44, 0.45)
        for i in keep[:100]:
            x, y, w, h = xywh[i]
            box = [
                max(0, x / width),
                max(0, y / height),
                min(1, (x + w) / width),
                min(1, (y + h) / height),
            ]
            if box[0] < box[2] and box[1] < box[3]:
                self.boxes.append([box, float(scores[indices[i]]), int(labels[i])])
        return self.boxes
