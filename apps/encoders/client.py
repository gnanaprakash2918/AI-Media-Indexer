from __future__ import annotations

import asyncio
import base64
import io
import wave
from collections.abc import Sequence
from typing import Any, Self

import httpx
import numpy as np
from PIL import Image

from apps.worker.adapters.bge_m3 import BGEM3EncodedBatch, SparseVectorData


def _encode_image_b64(item: Image.Image | np.ndarray | bytes) -> str:
    if isinstance(item, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(item)).decode("ascii")
    if isinstance(item, np.ndarray):
        arr = item if item.dtype == np.uint8 else np.clip(item, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
    elif isinstance(item, Image.Image):
        pil_img = item.convert("RGB")
    else:
        raise TypeError(f"Unsupported image payload: {type(item)!r}")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_wav_b64(waveform: np.ndarray, sample_rate: int = 16000) -> str:
    pcm16 = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
    int16 = (pcm16 * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RemoteEncoderClient:
    """Async client calling the shared apps/encoders microservice (with worker & API adapter shims)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8002",
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def encode_siglip_images(
        self, images: Sequence[Image.Image | np.ndarray | bytes]
    ) -> np.ndarray:
        if not images:
            return np.empty((0, 1152), dtype=np.float16)
        payload = {"images_b64": [_encode_image_b64(img) for img in images]}
        resp = await self._client.post("/v1/encode/siglip", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return np.asarray(data["embeddings"], dtype=np.float16)

    async def encode_siglip_text(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.post("/v1/encode/siglip", json={"texts": texts})
        resp.raise_for_status()
        return list(resp.json()["embeddings"])

    async def encode_hybrid(self, texts: Sequence[str]) -> BGEM3EncodedBatch:
        if not texts:
            return BGEM3EncodedBatch(
                dense=np.empty((0, 1024), dtype=np.float32),
                sparse=[],
            )
        resp = await self._client.post("/v1/encode/bge-m3", json={"texts": list(texts)})
        resp.raise_for_status()
        data = resp.json()
        dense = np.asarray(data["dense"], dtype=np.float32)
        sparse = [
            SparseVectorData(
                indices=[int(i) for i in item.get("indices", [])],
                values=[float(v) for v in item.get("values", [])],
            )
            for item in data.get("sparse", [])
        ]
        return BGEM3EncodedBatch(dense=dense, sparse=sparse)

    async def encode_clap_audio(
        self, waveforms: Sequence[np.ndarray], *, sample_rate: int = 16000
    ) -> np.ndarray:
        if not waveforms:
            return np.empty((0, 512), dtype=np.float16)
        payload = {"audio_b64": [_encode_wav_b64(w, sample_rate) for w in waveforms]}
        resp = await self._client.post("/v1/encode/clap", json=payload)
        resp.raise_for_status()
        return np.asarray(resp.json()["embeddings"], dtype=np.float16)

    async def encode_clap_text(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.post("/v1/encode/clap", json={"texts": texts})
        resp.raise_for_status()
        return list(resp.json()["embeddings"])

    def encode_images_sync(
        self, images: Sequence[Image.Image | np.ndarray | bytes]
    ) -> np.ndarray:
        return asyncio.run(self.encode_siglip_images(images))

    def encode_texts_sync(self, texts: Sequence[str]) -> BGEM3EncodedBatch:
        return asyncio.run(self.encode_hybrid(texts))

    async def fetch_stats(self) -> dict[str, Any]:
        resp = await self._client.get("/v1/stats")
        resp.raise_for_status()
        return dict(resp.json())


class RemoteSigLIPAdapter:
    """Drop-in SigLIPAdapter replacement delegating image/text encoding to apps/encoders."""

    def __init__(self, base_url: str, *, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._sync_client: httpx.Client | None = None

    def load(self) -> RemoteSigLIPAdapter:
        if self._sync_client is None:
            self._sync_client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self

    def unload(self) -> None:
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    def encode_images(
        self,
        images: Sequence[Image.Image | np.ndarray | bytes],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        del batch_size
        if not images:
            return np.empty((0, 1152), dtype=np.float16)
        client = self.load()._sync_client
        assert client is not None
        resp = client.post(
            "/v1/encode/siglip",
            json={"images_b64": [_encode_image_b64(img) for img in images]},
        )
        resp.raise_for_status()
        return np.asarray(resp.json()["embeddings"], dtype=np.float16)

    async def encode_text(self, texts: list[str]) -> list[list[float]]:
        async with RemoteEncoderClient(self.base_url, timeout=self.timeout) as rc:
            return await rc.encode_siglip_text(texts)


class RemoteBGEM3Adapter:
    """Drop-in BGEM3Adapter replacement delegating dense+sparse encoding to apps/encoders."""

    def __init__(self, base_url: str, *, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._sync_client: httpx.Client | None = None

    def load(self) -> RemoteBGEM3Adapter:
        if self._sync_client is None:
            self._sync_client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self

    def unload(self) -> None:
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> BGEM3EncodedBatch:
        del batch_size
        if not texts:
            return BGEM3EncodedBatch(
                dense=np.empty((0, 1024), dtype=np.float32),
                sparse=[],
            )
        client = self.load()._sync_client
        assert client is not None
        resp = client.post("/v1/encode/bge-m3", json={"texts": list(texts)})
        resp.raise_for_status()
        data = resp.json()
        dense = np.asarray(data["dense"], dtype=np.float32)
        sparse = [
            SparseVectorData(
                indices=[int(i) for i in item.get("indices", [])],
                values=[float(v) for v in item.get("values", [])],
            )
            for item in data.get("sparse", [])
        ]
        return BGEM3EncodedBatch(dense=dense, sparse=sparse)

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> BGEM3EncodedBatch:
        return self.encode_batch(texts, batch_size=batch_size)

    async def encode_text(self, texts: list[str]) -> list[list[float]]:
        batch = await self.encode_hybrid(texts)
        return list(np.asarray(batch.dense, dtype=np.float32).tolist())

    async def encode_hybrid(self, texts: Sequence[str]) -> BGEM3EncodedBatch:
        async with RemoteEncoderClient(self.base_url, timeout=self.timeout) as rc:
            return await rc.encode_hybrid(texts)


__all__ = ["RemoteBGEM3Adapter", "RemoteEncoderClient", "RemoteSigLIPAdapter"]
