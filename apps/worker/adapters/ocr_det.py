from __future__ import annotations

import asyncio
import gc
import io
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from PIL import Image

from packages.core.domain import NormBox


def _to_rgb_array(frame: Image.Image | np.ndarray | bytes) -> np.ndarray:
    if isinstance(frame, np.ndarray):
        arr = frame
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("RGB"), dtype=np.uint8)
    if isinstance(frame, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(frame))) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    raise TypeError(f"Unsupported frame type for OCR detection: {type(frame)!r}")


def _poly_to_norm_box(poly: Any, width: int, height: int) -> NormBox | None:
    if width <= 0 or height <= 0:
        return None
    pts = np.asarray(poly, dtype=np.float64)
    if pts.ndim == 1 and pts.size == 4:
        x1, y1, x2, y2 = pts.tolist()
    elif pts.ndim >= 2 and pts.shape[-1] >= 2:
        xs = pts[..., 0]
        ys = pts[..., 1]
        x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    else:
        return None

    nx1 = max(0.0, min(1.0, x1 / width))
    ny1 = max(0.0, min(1.0, y1 / height))
    nx2 = max(0.0, min(1.0, x2 / width))
    ny2 = max(0.0, min(1.0, y2 / height))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return NormBox(x1=nx1, y1=ny1, x2=nx2, y2=ny2)


def _extract_polys_from_result(raw: Any) -> list[Any]:
    if raw is None:
        return []
    # RapidOCR format: (dt_boxes, elapse) or list of [box, text, score] or list of boxes
    if isinstance(raw, tuple) and len(raw) >= 1:
        raw = raw[0]
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        return list(raw)
    if isinstance(raw, list):
        # PaddleOCR v3 TextDetection returns list[dict/Result] with 'dt_polys'
        if raw and isinstance(raw[0], dict) and "dt_polys" in raw[0]:
            polys: list[Any] = []
            for item in raw:
                polys.extend(list(item.get("dt_polys") or []))
            return polys
        # PaddleOCR v3 Result objects with .get('dt_polys') or .json['res']['dt_polys']
        if raw and hasattr(raw[0], "get"):
            polys = []
            for item in raw:
                dt_polys = item.get("dt_polys")
                if dt_polys is not None:
                    polys.extend(list(dt_polys))
            if polys:
                return polys
        # PaddleOCR v2 det=True, rec=False returns [ [poly1, poly2, ...] ] or [poly1, ...]
        if len(raw) == 1 and isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], list):
            # Check if raw[0][0] is a polygon (list of [x, y] points)
            first = raw[0][0]
            if isinstance(first[0], (list, tuple, np.ndarray)):
                return list(raw[0])
        return raw
    return []


class PaddleOCRDetAdapter:
    """Text-detection-only OCR adapter (bounding boxes only, no recognition).

    Prefers PaddleOCR's detection-only pipeline (`TextDetection` / `PaddleOCR(rec=False)`)
    when `paddlepaddle` is installed, and transparently falls back to PP-OCR ONNX detection
    via `rapidocr_onnxruntime` when running on runtimes without PaddlePaddle wheels (e.g. Python 3.14).
    """

    def __init__(
        self,
        *,
        lang: str = "en",
        use_gpu: bool | None = None,
        backend: str = "auto",
        detector: Callable[[np.ndarray], Any] | None = None,
    ) -> None:
        self.lang = lang
        self.use_gpu = use_gpu
        self.backend = backend
        self._detector = detector
        self._backend_used: str | None = "custom" if detector is not None else None

    def load(self) -> None:
        """Initialize the text-detection-only backend."""
        if self._detector is not None:
            return

        if self.backend in {"auto", "paddleocr"}:
            try:
                import paddle  # type: ignore[import-not-found]
                import paddleocr  # type: ignore[import-not-found]

                if hasattr(paddleocr, "TextDetection"):
                    det = paddleocr.TextDetection()
                    self._detector = lambda img: det.predict(img)
                    self._backend_used = "paddleocr_v3"
                    return

                use_gpu = self.use_gpu
                if use_gpu is None:
                    use_gpu = bool(getattr(paddle, "is_compiled_with_cuda", lambda: False)())
                ocr = paddleocr.PaddleOCR(
                    use_angle_cls=False,
                    lang=self.lang,
                    use_gpu=use_gpu,
                    show_log=False,
                )
                self._detector = lambda img: ocr.ocr(img, det=True, rec=False, cls=False)
                self._backend_used = "paddleocr_v2"
                return
            except ImportError:
                if self.backend == "paddleocr":
                    raise

        if self.backend in {"auto", "rapidocr"}:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

            use_cuda = self.use_gpu
            if use_cuda is None:
                try:
                    import onnxruntime as ort  # type: ignore[import-untyped]

                    use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
                except ImportError:
                    use_cuda = False

            rapid = RapidOCR(det_use_cuda=bool(use_cuda))
            self._detector = lambda img: rapid(img, use_det=True, use_cls=False, use_rec=False)
            self._backend_used = "rapidocr_onnx"
            return

        raise ValueError(f"Unsupported OCR backend: {self.backend!r}")

    def unload(self) -> None:
        """Release detector references."""
        self._detector = None
        gc.collect()

    def detect_boxes(self, frame: Image.Image | np.ndarray | bytes) -> list[NormBox]:
        """Detect normalized text bounding boxes in a single RGB frame."""
        self.load()
        assert self._detector is not None

        rgb = _to_rgb_array(frame)
        height, width = rgb.shape[:2]
        if height <= 0 or width <= 0:
            return []

        raw = self._detector(rgb)
        polys = _extract_polys_from_result(raw)
        boxes: list[NormBox] = []
        for poly in polys:
            box = _poly_to_norm_box(poly, width=width, height=height)
            if box is not None:
                boxes.append(box)
        return boxes

    def detect_boxes_batch(
        self, frames: Sequence[Image.Image | np.ndarray | bytes]
    ) -> list[list[NormBox]]:
        """Detect normalized text bounding boxes for each frame in a sequence."""
        if not frames:
            return []
        self.load()
        return [self.detect_boxes(frame) for frame in frames]

    async def detect_text_boxes(self, frame: bytes) -> list[NormBox]:
        """OCRDetector protocol method."""
        return await asyncio.to_thread(self.detect_boxes, frame)


__all__ = ["PaddleOCRDetAdapter"]
