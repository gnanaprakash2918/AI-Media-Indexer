from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_CLOCK_RE = re.compile(
    r"(?:(\d{4}[-/]\d{2}[-/]\d{2})[T\s]+)?(\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)"
)


@dataclass(frozen=True, slots=True)
class OCRLine:
    text: str
    confidence: float
    box: tuple[float, float, float, float] | None = None  # normalized x1, y1, x2, y2


class OCRAdapter(Protocol):
    async def extract_lines(self, image: Image.Image) -> list[OCRLine]: ...


def parse_burned_in_clock(text: str) -> str | None:
    """Extract burned-in date/time string from OCR text for CCTV/timecode alignment."""
    match = _CLOCK_RE.search(text or "")
    if not match:
        return None
    date_part, time_part = match.groups()
    return f"{date_part} {time_part}" if date_part else time_part


def frame_changed_significantly(
    prev_img: Image.Image | None,
    curr_img: Image.Image,
    *,
    threshold: float = 0.04,
) -> bool:
    """Skip redundant OCR on near-identical frames."""
    if prev_img is None:
        return True
    a = np.asarray(prev_img.convert("L").resize((64, 36)), dtype=np.float32) / 255.0
    b = np.asarray(curr_img.convert("L").resize((64, 36)), dtype=np.float32) / 255.0
    return float(np.mean(np.abs(a - b))) >= threshold


class RapidOCRAdapter:
    """Fast ONNX OCR via rapidocr-onnxruntime with graceful empty fallback."""

    def __init__(self, *, min_confidence: float = 0.5) -> None:
        self.min_confidence = min_confidence
        self._engine: Any = None
        self._lock = asyncio.Lock()

    def _ensure_engine_sync(self) -> Any:
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        except Exception as exc:
            logger.info("RapidOCR unavailable (%s); OCR disabled", exc)
            self._engine = False
        return self._engine

    def _run_sync(self, image: Image.Image) -> list[OCRLine]:
        engine = self._ensure_engine_sync()
        if not engine or engine is False:
            return []
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        result, _ = engine(rgb)
        if not result:
            return []
        lines: list[OCRLine] = []
        for poly, txt, conf in result:
            score = float(conf)
            if score < self.min_confidence or not str(txt).strip():
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            box = (
                max(0.0, min(xs) / max(1, w)),
                max(0.0, min(ys) / max(1, h)),
                min(1.0, max(xs) / max(1, w)),
                min(1.0, max(ys) / max(1, h)),
            )
            lines.append(OCRLine(text=str(txt).strip(), confidence=score, box=box))
        return lines

    async def extract_lines(self, image: Image.Image) -> list[OCRLine]:
        async with self._lock:
            return await asyncio.to_thread(self._run_sync, image)


async def extract_unique_ocr(
    ocr: OCRAdapter,
    images: Sequence[Image.Image],
) -> tuple[str, list[str]]:
    """Run selective OCR only on changed frames and deduplicate repeated text."""
    seen: dict[str, None] = {}
    clocks: list[str] = []
    prev: Image.Image | None = None
    for img in images:
        if not frame_changed_significantly(prev, img):
            continue
        prev = img
        for line in await ocr.extract_lines(img):
            seen.setdefault(line.text, None)
            clk = parse_burned_in_clock(line.text)
            if clk:
                clocks.append(clk)
    return " ".join(seen.keys()), clocks
