from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-2"
DEFAULT_EMBEDDING_DIM = 768


def l2_normalize(vectors: np.ndarray, *, target_dim: int | None = None) -> np.ndarray:
    """Truncate optionally (MRL), validate finite values, and L2-normalize row-wise."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if target_dim is not None and target_dim < arr.shape[1]:
        arr = arr[:, :target_dim]
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values detected in embedding output (check dtype != fp16)")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


@dataclass(frozen=True, slots=True)
class FusedInput:
    """Multimodal input bundle for unified EmbeddingGemma 2 fused representation."""

    text: str = ""
    image: Image.Image | None = None
    audio: np.ndarray | None = None
    sample_rate: int = 16000


class MultimodalEmbedder(Protocol):
    """Protocol for unified 768-d multimodal embedding backends."""

    dim: int

    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...
    async def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...
    async def embed_audio(
        self, waveforms: Sequence[np.ndarray], *, sample_rate: int = 16000
    ) -> np.ndarray: ...
    async def embed_fused(self, items: Sequence[FusedInput]) -> np.ndarray: ...


class EmbeddingGemma2Adapter:
    """EmbeddingGemma 2 adapter running in bf16/fp32 with full 768-d normalization."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_EMBEDDING_MODEL,
        dim: int = DEFAULT_EMBEDDING_DIM,
        dtype: str = "bfloat16",
        device: str | None = None,
    ) -> None:
        if dtype.lower() in {"fp16", "float16", "half"}:
            raise ValueError("EmbeddingGemma 2 requires bfloat16 or float32 (never fp16)")
        self.model_id = model_id
        self.dim = dim
        self.dtype = dtype
        self.device = device
        self._model: Any = None
        self._lock = asyncio.Lock()

    def _ensure_model_sync(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = (
            torch.bfloat16
            if self.dtype == "bfloat16" and resolved_device.startswith("cuda")
            else torch.float32
        )
        logger.info("Loading %s on %s (%s)", self.model_id, resolved_device, torch_dtype)
        self._model = SentenceTransformer(
            self.model_id,
            device=resolved_device,
            trust_remote_code=True,
            model_kwargs={"torch_dtype": torch_dtype},
        )
        return self._model

    async def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                await asyncio.to_thread(self._ensure_model_sync)
        return self._model

    def _encode_sync(self, inputs: Sequence[Any], batch_size: int = 32) -> np.ndarray:
        model = self._ensure_model_sync()
        raw = model.encode(
            list(inputs),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return l2_normalize(raw, target_dim=self.dim)

    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        await self._get_model()
        return await asyncio.to_thread(self._encode_sync, list(texts))

    async def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        await self._get_model()
        return await asyncio.to_thread(self._encode_sync, list(images))

    async def embed_audio(
        self, waveforms: Sequence[np.ndarray], *, sample_rate: int = 16000
    ) -> np.ndarray:
        if not waveforms:
            return np.zeros((0, self.dim), dtype=np.float32)
        await self._get_model()
        payloads = [{"audio": np.asarray(w, dtype=np.float32), "sampling_rate": sample_rate} for w in waveforms]
        return await asyncio.to_thread(self._encode_sync, payloads, 16)

    async def embed_fused(self, items: Sequence[FusedInput]) -> np.ndarray:
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        await self._get_model()
        payloads: list[Any] = []
        for item in items:
            parts: list[Any] = []
            if item.text:
                parts.append(item.text)
            if item.image is not None:
                parts.append(item.image)
            if item.audio is not None and len(item.audio) > 0:
                parts.append({"audio": np.asarray(item.audio, dtype=np.float32), "sampling_rate": item.sample_rate})
            payloads.append(parts if len(parts) > 1 else (parts[0] if parts else ""))
        try:
            return await asyncio.to_thread(self._encode_sync, payloads, 16)
        except Exception:
            # Fallback: normalized average of available unimodal embeddings
            vecs: list[np.ndarray] = []
            for item in items:
                components: list[np.ndarray] = []
                if item.text:
                    components.append((await self.embed_texts([item.text]))[0])
                if item.image is not None:
                    components.append((await self.embed_images([item.image]))[0])
                if item.audio is not None and len(item.audio) > 0:
                    components.append((await self.embed_audio([item.audio], sample_rate=item.sample_rate))[0])
                if components:
                    vecs.append(l2_normalize(np.mean(components, axis=0))[0])
                else:
                    vecs.append(np.zeros(self.dim, dtype=np.float32))
            return np.vstack(vecs)


class DeterministicHashEmbedder:
    """Zero-dependency 768-d deterministic embedder for CI/unit tests without GPU weights."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.dim = dim

    def _hash_vec(self, seed_bytes: bytes) -> np.ndarray:
        out = np.empty(self.dim, dtype=np.float32)
        counter = 0
        pos = 0
        while pos < self.dim:
            digest = hashlib.sha256(seed_bytes + counter.to_bytes(4, "little")).digest()
            vals = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) - 127.5
            take = min(len(vals), self.dim - pos)
            out[pos : pos + take] = vals[:take]
            pos += take
            counter += 1
        return l2_normalize(out)[0]

    async def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._hash_vec(t.encode("utf-8")) for t in texts])

    async def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = [self._hash_vec(im.resize((16, 16)).tobytes()) for im in images]
        return np.vstack(vecs)

    async def embed_audio(
        self, waveforms: Sequence[np.ndarray], *, sample_rate: int = 16000
    ) -> np.ndarray:
        if not waveforms:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = [
            self._hash_vec(np.asarray(w[:4096], dtype=np.float32).tobytes() + str(sample_rate).encode())
            for w in waveforms
        ]
        return np.vstack(vecs)

    async def embed_fused(self, items: Sequence[FusedInput]) -> np.ndarray:
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[np.ndarray] = []
        for item in items:
            parts: list[np.ndarray] = []
            if item.text:
                parts.append((await self.embed_texts([item.text]))[0])
            if item.image is not None:
                parts.append((await self.embed_images([item.image]))[0])
            if item.audio is not None and len(item.audio) > 0:
                parts.append((await self.embed_audio([item.audio], sample_rate=item.sample_rate))[0])
            out.append(l2_normalize(np.mean(parts, axis=0))[0] if parts else np.zeros(self.dim, dtype=np.float32))
        return np.vstack(out)
