from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from packages.core.domain import NormBox, TimeSpanMs


@runtime_checkable
class FrameEncoder(Protocol):
    async def encode_frames(self, frames: list[bytes]) -> list[list[float]]: ...


@runtime_checkable
class ShotDetector(Protocol):
    async def detect_shots(self, video_path: str) -> list[TimeSpanMs]: ...


@runtime_checkable
class OCRDetector(Protocol):
    async def detect_text_boxes(self, frame: bytes) -> list[NormBox]: ...


@runtime_checkable
class OCRRecognizer(Protocol):
    async def recognize_text(self, frame: bytes, boxes: list[NormBox]) -> list[str]: ...


@runtime_checkable
class ObjectDetector(Protocol):
    async def detect_objects(self, frame: bytes) -> list[dict[str, Any]]: ...


@runtime_checkable
class FaceEmbedder(Protocol):
    async def embed_faces(self, frame: bytes, boxes: list[NormBox]) -> list[list[float]]: ...
