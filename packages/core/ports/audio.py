from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ASR(Protocol):
    async def transcribe(self, audio_path: str, language: str | None = None) -> list[dict[str, Any]]: ...


@runtime_checkable
class Diarizer(Protocol):
    async def diarize(self, audio_path: str) -> list[dict[str, Any]]: ...


@runtime_checkable
class AudioTagger(Protocol):
    async def tag_audio(self, audio_bytes: bytes) -> list[dict[str, Any]]: ...


@runtime_checkable
class AudioEncoder(Protocol):
    async def encode_audio(self, audio_bytes: bytes) -> list[float]: ...


@runtime_checkable
class EmotionModel(Protocol):
    async def predict_emotion(self, audio_bytes: bytes) -> dict[str, float]: ...
