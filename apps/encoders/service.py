from __future__ import annotations

import argparse
import asyncio
import base64
import io
import logging
import time
import wave
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, status
from PIL import Image
from pydantic import BaseModel, Field

from apps.worker.adapters.audio_events import (
    CLAP_EMBED_DIM,
    CLAP_SAMPLE_RATE,
    AudioEventsAdapter,
    _resample_to_48k,
)
from apps.worker.adapters.audio_events import (
    _l2_normalize_fp16 as clap_l2_normalize,
)
from apps.worker.adapters.bge_m3 import (
    BGE_M3_EMBED_DIM,
    BGEM3Adapter,
    BGEM3EncodedBatch,
    SparseVectorData,
)
from apps.worker.adapters.siglip import (
    SIGLIP_EMBED_DIM,
    SigLIPAdapter,
    _l2_normalize_fp16,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BatchQueueStats:
    """Telemetry snapshot for a dynamic micro-batching queue."""

    name: str
    total_requests: int = 0
    total_items: int = 0
    total_batches: int = 0
    last_batch_size: int = 0
    max_observed_batch_size: int = 0
    avg_wait_ms: float = 0.0

    @property
    def avg_batch_size(self) -> float:
        return round(self.total_items / max(1, self.total_batches), 3) if self.total_batches else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total_requests": self.total_requests,
            "total_items": self.total_items,
            "total_batches": self.total_batches,
            "last_batch_size": self.last_batch_size,
            "max_observed_batch_size": self.max_observed_batch_size,
            "avg_batch_size": self.avg_batch_size,
            "avg_wait_ms": round(self.avg_wait_ms, 3),
        }


@dataclass(slots=True)
class _QueuedBatchItem[T_in, T_out]:
    payload: T_in
    future: asyncio.Future[T_out]
    enqueued_at: float


class DynamicBatchQueue[T_in, T_out]:
    """Coalesce concurrent encoding items into unified GPU batches."""

    def __init__(
        self,
        name: str,
        worker_fn: Callable[[list[T_in]], Awaitable[list[T_out]] | list[T_out]],
        *,
        max_batch_size: int = 32,
        max_wait_ms: float = 12.0,
    ) -> None:
        self.name = name
        self._worker_fn = worker_fn
        self.max_batch_size = max(1, max_batch_size)
        self.max_wait_s = max(0.001, max_wait_ms / 1000.0)
        self.stats = BatchQueueStats(name=name)
        self._queue: asyncio.Queue[_QueuedBatchItem[T_in, T_out] | None] = asyncio.Queue()
        self._runner: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    def _ensure_started(self) -> None:
        if self._runner is None or self._runner.done():
            self._closed = False
            self._runner = asyncio.create_task(self._drain_loop(), name=f"batch-queue-{self.name}")

    async def start(self) -> None:
        async with self._lock:
            self._ensure_started()

    async def stop(self) -> None:
        async with self._lock:
            self._closed = True
            if self._runner is not None and not self._runner.done():
                await self._queue.put(None)
                try:
                    await self._runner
                except asyncio.CancelledError:
                    pass
            self._runner = None

    async def submit_many(self, items: Sequence[T_in]) -> list[T_out]:
        if not items:
            return []
        async with self._lock:
            if self._closed:
                self._closed = False
            self._ensure_started()

        loop = asyncio.get_running_loop()
        now = time.perf_counter()
        self.stats.total_requests += 1
        futures: list[asyncio.Future[T_out]] = []
        for item in items:
            fut: asyncio.Future[T_out] = loop.create_future()
            futures.append(fut)
            await self._queue.put(_QueuedBatchItem(payload=item, future=fut, enqueued_at=now))
        return list(await asyncio.gather(*futures))

    async def _drain_loop(self) -> None:
        while True:
            first = await self._queue.get()
            if first is None:
                break

            batch: list[_QueuedBatchItem[T_in, T_out]] = [first]
            deadline = time.perf_counter() + self.max_wait_s

            while len(batch) < self.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    while len(batch) < self.max_batch_size and not self._queue.empty():
                        nxt = self._queue.get_nowait()
                        if nxt is None:
                            await self._queue.put(None)
                            break
                        batch.append(nxt)
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                if nxt is None:
                    await self._queue.put(None)
                    break
                batch.append(nxt)

            wait_ms_avg = (
                sum((time.perf_counter() - item.enqueued_at) * 1000.0 for item in batch) / len(batch)
            )
            payloads = [item.payload for item in batch]
            try:
                maybe_out = self._worker_fn(payloads)
                if asyncio.iscoroutine(maybe_out) or isinstance(maybe_out, Awaitable):
                    outputs = await maybe_out
                else:
                    outputs = maybe_out
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"Batch queue {self.name} expected {len(batch)} outputs, got {len(outputs)}"
                    )
                for item, out in zip(batch, outputs, strict=True):
                    if not item.future.done():
                        item.future.set_result(out)
                self.stats.total_batches += 1
                self.stats.total_items += len(batch)
                self.stats.last_batch_size = len(batch)
                self.stats.max_observed_batch_size = max(
                    self.stats.max_observed_batch_size, len(batch)
                )
                self.stats.avg_wait_ms = (
                    wait_ms_avg
                    if self.stats.total_batches == 1
                    else (self.stats.avg_wait_ms * 0.8 + wait_ms_avg * 0.2)
                )
            except (RuntimeError, ValueError, TypeError, OSError) as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)


def _decode_b64_image(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _decode_b64_wav(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        pcm_bytes = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV bytes, got width={width}")
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return _resample_to_48k(arr, sr)


class EncoderServiceBackend:
    """Thread/async-safe dynamic-batching facade over SigLIP, BGE-M3, and CLAP."""

    def __init__(
        self,
        *,
        siglip: Any = None,
        bge_m3: Any = None,
        clap: Any = None,
        max_batch_size: int = 32,
        max_wait_ms: float = 12.0,
        device: str | None = None,
    ) -> None:
        self.device = device
        self.siglip = siglip or SigLIPAdapter(device=device, batch_size=max_batch_size)
        self.bge_m3 = bge_m3 or BGEM3Adapter(device=device, batch_size=max_batch_size)
        self.clap = clap or AudioEventsAdapter(device=device)

        self.siglip_image_queue: DynamicBatchQueue[np.ndarray, list[float]] = DynamicBatchQueue(
            "siglip_image",
            self._run_siglip_images,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )
        self.siglip_text_queue: DynamicBatchQueue[str, list[float]] = DynamicBatchQueue(
            "siglip_text",
            self._run_siglip_texts,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )
        self.bge_queue: DynamicBatchQueue[str, tuple[list[float], dict[str, Any]]] = (
            DynamicBatchQueue(
                "bge_m3",
                self._run_bge_texts,
                max_batch_size=max_batch_size,
                max_wait_ms=max_wait_ms,
            )
        )
        self.clap_audio_queue: DynamicBatchQueue[np.ndarray, list[float]] = DynamicBatchQueue(
            "clap_audio",
            self._run_clap_audio,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )
        self.clap_text_queue: DynamicBatchQueue[str, list[float]] = DynamicBatchQueue(
            "clap_text",
            self._run_clap_texts,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
        )

    async def start(self) -> None:
        await asyncio.gather(
            self.siglip_image_queue.start(),
            self.siglip_text_queue.start(),
            self.bge_queue.start(),
            self.clap_audio_queue.start(),
            self.clap_text_queue.start(),
        )

    async def stop(self) -> None:
        await asyncio.gather(
            self.siglip_image_queue.stop(),
            self.siglip_text_queue.stop(),
            self.bge_queue.stop(),
            self.clap_audio_queue.stop(),
            self.clap_text_queue.stop(),
        )

    def stats(self) -> dict[str, dict[str, Any]]:
        return {
            q.name: q.stats.to_dict()
            for q in (
                self.siglip_image_queue,
                self.siglip_text_queue,
                self.bge_queue,
                self.clap_audio_queue,
                self.clap_text_queue,
            )
        }

    def _run_siglip_images_sync(self, images: list[np.ndarray]) -> list[list[float]]:
        arr = self.siglip.encode_images(images, batch_size=len(images))
        return np.asarray(arr, dtype=np.float32).tolist()

    async def _run_siglip_images(self, images: list[np.ndarray]) -> list[list[float]]:
        return await asyncio.to_thread(self._run_siglip_images_sync, images)

    def _run_siglip_texts_sync(self, texts: list[str]) -> list[list[float]]:
        encode_text = getattr(self.siglip, "encode_text", None)
        if callable(encode_text):
            out = encode_text(texts)
            return [list(map(float, row)) for row in out]
        # Deterministic fallback via tokenizer + backbone text_model when custom stub lacks encode_text
        import torch
        from transformers import AutoTokenizer

        if getattr(self.siglip, "_model", None) is None:
            self.siglip.load()
        tokenizer = AutoTokenizer.from_pretrained(self.siglip.model_name)
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        device = getattr(self.siglip, "_resolved_device", None) or "cpu"
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            feats = self.siglip._model.get_text_features(**inputs)
        arr = _l2_normalize_fp16(feats.detach().float().cpu().numpy()).astype(np.float32)
        return arr.tolist()

    async def _run_siglip_texts(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._run_siglip_texts_sync, texts)

    def _run_bge_texts_sync(self, texts: list[str]) -> list[tuple[list[float], dict[str, Any]]]:
        encode_fn = (
            self.bge_m3.encode_batch
            if hasattr(self.bge_m3, "encode_batch")
            else self.bge_m3.encode_texts
        )
        res: BGEM3EncodedBatch = encode_fn(texts, batch_size=len(texts))
        dense_rows = np.asarray(res.dense, dtype=np.float32).tolist()
        out: list[tuple[list[float], dict[str, Any]]] = []
        for idx, dense in enumerate(dense_rows):
            sp: SparseVectorData = (
                res.sparse[idx] if idx < len(res.sparse) else SparseVectorData([], [])
            )
            out.append((dense, {"indices": list(sp.indices), "values": list(sp.values)}))
        return out

    async def _run_bge_texts(self, texts: list[str]) -> list[tuple[list[float], dict[str, Any]]]:
        return await asyncio.to_thread(self._run_bge_texts_sync, texts)

    def _run_clap_audio_sync(self, waveforms: list[np.ndarray]) -> list[list[float]]:
        encode_audio = getattr(self.clap, "encode_audio_batch", None)
        if callable(encode_audio):
            out = encode_audio(waveforms, sample_rate=CLAP_SAMPLE_RATE)
            return np.asarray(out, dtype=np.float32).tolist()

        if getattr(self.clap, "_clap_model", None) is None:
            self.clap.load()
        import torch

        inputs = self.clap._clap_processor(
            audio=waveforms,
            sampling_rate=CLAP_SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        device = getattr(self.clap, "_resolved_device", None) or "cpu"
        tensor_inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            feats = self.clap._clap_model.get_audio_features(**tensor_inputs)
            if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
                feats = feats.pooler_output
            elif hasattr(feats, "audio_embeds") and feats.audio_embeds is not None:
                feats = feats.audio_embeds
        normed = clap_l2_normalize(feats.detach().float().cpu().numpy()).astype(np.float32)
        return normed.tolist()

    async def _run_clap_audio(self, waveforms: list[np.ndarray]) -> list[list[float]]:
        return await asyncio.to_thread(self._run_clap_audio_sync, waveforms)

    def _run_clap_texts_sync(self, texts: list[str]) -> list[list[float]]:
        encode_text = getattr(self.clap, "encode_text", None)
        if callable(encode_text):
            out = encode_text(texts)
            return [list(map(float, row)) for row in out]
        if getattr(self.clap, "_clap_model", None) is None:
            self.clap.load()
        import torch

        inputs = self.clap._clap_processor(text=texts, return_tensors="pt", padding=True)
        device = getattr(self.clap, "_resolved_device", None) or "cpu"
        tensor_inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
        with torch.inference_mode():
            feats = self.clap._clap_model.get_text_features(**tensor_inputs)
            if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
                feats = feats.pooler_output
            elif hasattr(feats, "text_embeds") and feats.text_embeds is not None:
                feats = feats.text_embeds
        normed = clap_l2_normalize(feats.detach().float().cpu().numpy()).astype(np.float32)
        return normed.tolist()

    async def _run_clap_texts(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._run_clap_texts_sync, texts)

    async def encode_siglip(
        self,
        *,
        images_b64: Sequence[str] | None = None,
        texts: Sequence[str] | None = None,
    ) -> list[list[float]]:
        if images_b64:
            decoded = [_decode_b64_image(b) for b in images_b64]
            return await self.siglip_image_queue.submit_many(decoded)
        if texts:
            return await self.siglip_text_queue.submit_many(list(texts))
        return []

    async def encode_bge_m3(self, texts: Sequence[str]) -> tuple[list[list[float]], list[dict[str, Any]]]:
        if not texts:
            return [], []
        results = await self.bge_queue.submit_many(list(texts))
        return [r[0] for r in results], [r[1] for r in results]

    async def encode_clap(
        self,
        *,
        audio_b64: Sequence[str] | None = None,
        texts: Sequence[str] | None = None,
    ) -> list[list[float]]:
        if audio_b64:
            waves = [_decode_b64_wav(a) for a in audio_b64]
            return await self.clap_audio_queue.submit_many(waves)
        if texts:
            return await self.clap_text_queue.submit_many(list(texts))
        return []


class SigLIPEncodeRequest(BaseModel):
    images_b64: list[str] = Field(default_factory=list)
    texts: list[str] = Field(default_factory=list)


class BGEM3EncodeRequest(BaseModel):
    texts: list[str] = Field(min_length=1)


class CLAPEncodeRequest(BaseModel):
    audio_b64: list[str] = Field(default_factory=list)
    texts: list[str] = Field(default_factory=list)


def create_encoder_app(backend: EncoderServiceBackend | None = None) -> FastAPI:
    """Create the shared dynamic-batching FastAPI encoder microservice."""
    service = backend or EncoderServiceBackend()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> Any:
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="ai-media-indexer-encoders", version="0.1.0", lifespan=_lifespan)
    app.state.backend = service

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": ["siglip", "bge-m3", "clap"],
            "stats": service.stats(),
        }

    @app.get("/v1/stats")
    async def get_stats() -> dict[str, Any]:
        return {"queues": service.stats()}

    @app.post("/v1/encode/siglip")
    async def encode_siglip_endpoint(body: SigLIPEncodeRequest) -> dict[str, Any]:
        if bool(body.images_b64) == bool(body.texts):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Provide exactly one of images_b64 or texts",
            )
        embeddings = await service.encode_siglip(
            images_b64=body.images_b64 or None,
            texts=body.texts or None,
        )
        return {
            "embeddings": embeddings,
            "dim": SIGLIP_EMBED_DIM,
            "stats": service.stats(),
        }

    @app.post("/v1/encode/bge-m3")
    async def encode_bge_endpoint(body: BGEM3EncodeRequest) -> dict[str, Any]:
        dense, sparse = await service.encode_bge_m3(body.texts)
        return {
            "dense": dense,
            "sparse": sparse,
            "dim": BGE_M3_EMBED_DIM,
            "stats": service.stats(),
        }

    @app.post("/v1/encode/clap")
    async def encode_clap_endpoint(body: CLAPEncodeRequest) -> dict[str, Any]:
        if bool(body.audio_b64) == bool(body.texts):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Provide exactly one of audio_b64 or texts",
            )
        embeddings = await service.encode_clap(
            audio_b64=body.audio_b64 or None,
            texts=body.texts or None,
        )
        return {
            "embeddings": embeddings,
            "dim": CLAP_EMBED_DIM,
            "stats": service.stats(),
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Shared batched encoder microservice")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--max-wait-ms", type=float, default=12.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    backend = EncoderServiceBackend(
        max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms,
        device=args.device,
    )
    app = create_encoder_app(backend)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
