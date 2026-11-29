from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Captioner(Protocol):
    async def caption(self, frames: list[bytes], prompt: str | None = None) -> str: ...


@runtime_checkable
class LLMClient(Protocol):
    async def generate(self, prompt: str, **kwargs: Any) -> str: ...


@runtime_checkable
class TextEncoder(Protocol):
    async def encode_text(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class Reranker(Protocol):
    async def rerank(self, query: str, documents: list[str]) -> list[float]: ...


@runtime_checkable
class VectorIndex(Protocol):
    async def upsert(self, collection: str, points: list[dict[str, Any]]) -> None: ...
    async def search(
        self, collection: str, vector: list[float], limit: int = 10
    ) -> list[dict[str, Any]]: ...


@runtime_checkable
class ObjectStore(Protocol):
    async def put_object(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    async def get_object(self, key: str) -> bytes: ...
