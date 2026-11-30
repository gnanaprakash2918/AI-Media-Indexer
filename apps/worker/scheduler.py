from __future__ import annotations

import argparse
import asyncio
import gc
import inspect
import logging
import os
import signal
import socket
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.encoders.client import RemoteBGEM3Adapter, RemoteSigLIPAdapter
from apps.worker.adapters.bge_m3 import BGEM3Adapter
from apps.worker.adapters.vllm import VLLMVLMAdapter
from apps.worker.stages.s0_proxy import StageObjectStore, run_stage0_proxy
from apps.worker.stages.s1a_visual import VisualStageModels, run_stage1a_visual
from apps.worker.stages.s1b_audio import AudioStageModels, run_stage1b_audio
from apps.worker.stages.s2_events import run_stage2_events
from apps.worker.stages.s3_perception import run_stage3_perception
from apps.worker.stages.s4_vlm_captions import run_stage4_vlm_captions
from apps.worker.stages.s5_entity_cohesion import run_stage5_entity_cohesion
from apps.worker.stages.s6_hierarchy_index import run_stage6_hierarchy
from apps.worker.stages.s6_upsert import run_stage6_upsert
from packages.core.config import (
    Settings,
    manifest_from_settings,
    verify_startup_manifest,
)
from packages.core.db.models import ChunkState, Video
from packages.core.db.repos.chunk_repo import (
    claim_batch,
    mark_done,
    mark_failed,
    release_chunks,
    requeue_running,
)
from packages.core.db.session import (
    create_engine,
    create_session_factory,
    session_scope,
)
from packages.core.storage import create_object_store
from packages.core.telemetry import (
    TelemetryManager,
    get_telemetry,
    sample_gpu_utilization,
)
from packages.core.telemetry import TelemetryManager, get_telemetry, sample_gpu_utilization
from packages.core.vector import QdrantVectorIndex

logger = logging.getLogger(__name__)

STAGE_ORDER: tuple[str, ...] = (
    "s0_proxy",
    "s1b_audio",
    "s1a_visual",
    "s2_events",
    "s3_perception",
    "s4_vlm",
    "s5_cohesion",
    "s6_index",
)

WORKER_POOLS: dict[str, tuple[str, ...]] = {
    "all": STAGE_ORDER,
    "cpu-decode": ("s0_proxy", "s2_events"),
    "gpu-audio": ("s1b_audio",),
    "gpu-visual": ("s1a_visual", "s3_perception", "s5_cohesion", "s6_index"),
    "gpu-vlm": ("s4_vlm",),
    "llm-text": ("s5_cohesion", "s6_index"),
}


def resolve_pool_stages(pool: str) -> tuple[str, ...]:
    """Return the ordered stage tuple for a named resource pool."""
    if pool not in WORKER_POOLS:
        valid = ", ".join(sorted(WORKER_POOLS.keys()))
        raise ValueError(f"Unknown worker pool {pool!r}; expected one of: {valid}")
    return WORKER_POOLS[pool]


def _get_torch_module() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True if an exception represents a CUDA out-of-memory condition."""
    torch_mod = _get_torch_module()
    if torch_mod is not None:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    return "cuda out of memory" in str(exc).lower()


def unload_vram(model: Any = None) -> None:
    """Release a loaded stage model and clear CUDA cache when available."""
    del model
    gc.collect()
    torch_mod = _get_torch_module()
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()


async def run_with_oom_backoff(
    items: Sequence[Any],
    initial_batch_size: int,
    fn: Callable[[list[Any]], Awaitable[Any]],
) -> None:
    """Execute `fn` over `items`, halving batch size on CUDA OOM errors."""
    if not items:
        return
    batch_size = max(1, initial_batch_size)
    idx = 0
    total = len(items)
    while idx < total:
        sub_batch = list(items[idx : idx + batch_size])
        try:
            await fn(sub_batch)
            idx += len(sub_batch)
        except BaseException as exc:
            if not is_cuda_oom_error(exc):
                raise
            unload_vram()
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            logger.warning("CUDA OOM encountered; halving batch_size to %d", batch_size)


@dataclass(slots=True)
class WorkerContext:
    settings: Settings
    object_store: StageObjectStore
    worker_id: str
    pool: str = "all"
    cuda_device: str | None = None


@dataclass(slots=True)
class StageHandler:
    name: str
    process_batch: Callable[
        [AsyncSession, list[ChunkState], Any, WorkerContext],
        Awaitable[Sequence[UUID] | None],
    ]
    load_model: Callable[[], Any] | None = None
    unload_model: Callable[[Any], Awaitable[None] | None] = unload_vram
    stage_version: str = "1"
    batch_size: int = 4


@dataclass(slots=True)
class SchedulerStats:
    processed: dict[str, int] = field(default_factory=dict)
    failed: dict[str, int] = field(default_factory=dict)

    def record_done(self, stage: str, count: int) -> None:
        self.processed[stage] = self.processed.get(stage, 0) + count

    def record_failed(self, stage: str, count: int) -> None:
        self.failed[stage] = self.failed.get(stage, 0) + count


async def _process_s0_proxy_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    del model
    done_ids: list[UUID] = []
    for chunk in chunks:
        await run_stage0_proxy(
            session,
            context.object_store,
            chunk.video_id,
            stage_version=chunk.stage_version,
            priority=chunk.priority,
        )
        done_ids.append(chunk.id)
    return done_ids


async def _process_s1b_audio_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    models = model if isinstance(model, AudioStageModels) else AudioStageModels()
    done_ids: list[UUID] = []
    by_video: dict[UUID, list[ChunkState]] = {}
    for chunk in chunks:
        by_video.setdefault(chunk.video_id, []).append(chunk)

    for vid_id, vid_chunks in by_video.items():
        video = await session.get(Video, vid_id)
        if video is not None and video.wav_key:
            with tempfile.TemporaryDirectory(prefix=f"s1b_batch_{vid_id}_") as tmp_dir:
                local_wav = Path(tmp_dir) / "audio.wav"
                await context.object_store.get_file(video.wav_key, local_wav)
                for chunk in vid_chunks:
                    await run_stage1b_audio(
                        session,
                        context.object_store,
                        vid_id,
                        chunk,
                        models=models,
                        local_wav_path=local_wav,
                    )
                    done_ids.append(chunk.id)
        else:
            for chunk in vid_chunks:
                await run_stage1b_audio(
                    session,
                    context.object_store,
                    vid_id,
                    chunk,
                    models=models,
                )
                done_ids.append(chunk.id)
    return done_ids


async def _process_s1a_visual_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    models = model if isinstance(model, VisualStageModels) else VisualStageModels()
    done_ids: list[UUID] = []
    by_video: dict[UUID, list[ChunkState]] = {}
    for chunk in chunks:
        by_video.setdefault(chunk.video_id, []).append(chunk)

    for vid_id, vid_chunks in by_video.items():
        video = await session.get(Video, vid_id)
        if video is not None and video.proxy_key:
            with tempfile.TemporaryDirectory(prefix=f"s1a_batch_{vid_id}_") as tmp_dir:
                local_proxy = Path(tmp_dir) / "proxy.mp4"
                await context.object_store.get_file(video.proxy_key, local_proxy)
                for chunk in vid_chunks:
                    await run_stage1a_visual(
                        session,
                        context.object_store,
                        vid_id,
                        chunk,
                        models=models,
                        local_proxy_path=local_proxy,
                    )
                    done_ids.append(chunk.id)
        else:
            for chunk in vid_chunks:
                await run_stage1a_visual(
                    session,
                    context.object_store,
                    vid_id,
                    chunk,
                    models=models,
                )
                done_ids.append(chunk.id)
    return done_ids


async def _process_s2_events_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    del model
    done_ids: list[UUID] = []
    for chunk in chunks:
        await run_stage2_events(
            session,
            context.object_store,
            chunk.video_id,
        )
        done_ids.append(chunk.id)
    return done_ids


async def _process_s3_perception_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    del model
    done_ids: list[UUID] = []
    for chunk in chunks:
        await run_stage3_perception(
            session,
            context.object_store,
            chunk.video_id,
        )
        done_ids.append(chunk.id)
    return done_ids


async def _process_s4_vlm_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    done_ids: list[UUID] = []
    if isinstance(model, VLLMVLMAdapter):
        for chunk in chunks:
            await run_stage4_vlm_captions(
                session,
                context.object_store,
                chunk.video_id,
                vlm_adapter=model,
                settings=context.settings,
            )
            done_ids.append(chunk.id)
        return done_ids

    async with VLLMVLMAdapter.from_settings(context.settings) as adapter:
        for chunk in chunks:
            await run_stage4_vlm_captions(
                session,
                context.object_store,
                chunk.video_id,
                vlm_adapter=adapter,
                settings=context.settings,
            )
            done_ids.append(chunk.id)
    return done_ids


def _load_bge_m3_adapter() -> BGEM3Adapter:
    adapter = BGEM3Adapter()
    adapter.load()
    return adapter


async def _process_s5_cohesion_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    bge = model if model is not None else BGEM3Adapter()
    done_ids: list[UUID] = []
    for chunk in chunks:
        await run_stage5_entity_cohesion(
            session,
            context.object_store,
            chunk.video_id,
            bge_adapter=bge,
            settings=context.settings,
        )
        done_ids.append(chunk.id)
    return done_ids


async def _process_s6_index_batch(
    session: AsyncSession,
    chunks: list[ChunkState],
    model: Any,
    context: WorkerContext,
) -> list[UUID]:
    bge = model if model is not None else BGEM3Adapter()
    done_ids: list[UUID] = []
    manifest = manifest_from_settings(context.settings)
    async with QdrantVectorIndex(
        url=context.settings.qdrant_url,
        manifest=manifest,
    ) as q_index:
        for chunk in chunks:
            await run_stage6_hierarchy(
                session,
                chunk.video_id,
                settings=context.settings,
                manifest=manifest,
            )
            await run_stage6_upsert(
                session,
                context.object_store,
                chunk.video_id,
                qdrant_index=q_index,
                bge_adapter=bge,
                settings=context.settings,
                manifest=manifest,
            )
            done_ids.append(chunk.id)
    return done_ids


def _unload_stage_models(model: Any) -> None:
    if model is not None and hasattr(model, "unload"):
        model.unload()
    unload_vram(model)


def _load_visual_stage_models(settings: Settings | None = None) -> VisualStageModels:
    if settings is not None and settings.encoder_service_url:
        siglip: Any = RemoteSigLIPAdapter(settings.encoder_service_url)
    else:
        siglip = None
    models = VisualStageModels(siglip=siglip) if siglip is not None else VisualStageModels()
    return models.load()


def _load_text_encoder(settings: Settings | None = None) -> Any:
    if settings is not None and settings.encoder_service_url:
        return RemoteBGEM3Adapter(settings.encoder_service_url).load()
    return _load_bge_m3_adapter()


def default_stage_handlers(settings: Settings | None = None) -> dict[str, StageHandler]:
    """Return built-in stage handlers implemented so far."""
    return {
        "s0_proxy": StageHandler(
            name="s0_proxy",
            process_batch=_process_s0_proxy_batch,
            batch_size=1,
        ),
        "s1b_audio": StageHandler(
            name="s1b_audio",
            load_model=lambda: AudioStageModels().load(),
            unload_model=_unload_stage_models,
            process_batch=_process_s1b_audio_batch,
            batch_size=4,
        ),
        "s1a_visual": StageHandler(
            name="s1a_visual",
            load_model=lambda: _load_visual_stage_models(settings),
            unload_model=_unload_stage_models,
            process_batch=_process_s1a_visual_batch,
            batch_size=4,
        ),
        "s2_events": StageHandler(
            name="s2_events",
            process_batch=_process_s2_events_batch,
            batch_size=1,
        ),
        "s3_perception": StageHandler(
            name="s3_perception",
            process_batch=_process_s3_perception_batch,
            batch_size=1,
        ),
        "s4_vlm": StageHandler(
            name="s4_vlm",
            process_batch=_process_s4_vlm_batch,
            batch_size=1,
        ),
        "s5_cohesion": StageHandler(
            name="s5_cohesion",
            load_model=lambda: _load_text_encoder(settings),
            unload_model=_unload_stage_models,
            process_batch=_process_s5_cohesion_batch,
            batch_size=1,
        ),
        "s6_index": StageHandler(
            name="s6_index",
            load_model=lambda: _load_text_encoder(settings),
            unload_model=_unload_stage_models,
            process_batch=_process_s6_index_batch,
            batch_size=1,
        ),
    }


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


class StageMajorScheduler:
    """Stage-major worker loop draining one stage's queue before unloading VRAM."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        object_store: StageObjectStore,
        *,
        settings: Settings | None = None,
        handlers: Mapping[str, StageHandler] | None = None,
        stage_order: Sequence[str] | None = None,
        pool: str = "all",
        cuda_device: str | None = None,
        worker_id: str | None = None,
        reclaim_stale_seconds: float | None = 0.0,
        verify_manifest_on_start: bool = False,
        telemetry: TelemetryManager | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.object_store = object_store
        self.settings = settings or Settings()
        self.manifest = manifest_from_settings(self.settings)
        self.pool = pool
        self.cuda_device = cuda_device
        self.telemetry = telemetry or get_telemetry(
            service_name=self.settings.otel_service_name,
            otlp_endpoint=self.settings.otel_exporter_endpoint,
        )
        self.handlers = (
            dict(handlers)
            if handlers is not None
            else default_stage_handlers(settings=self.settings)
        )
        resolved_stages = (
            tuple(stage_order)
            if stage_order is not None
            else resolve_pool_stages(pool)
        )
        self.stage_order = resolved_stages
        dev_tag = f"-{cuda_device}" if cuda_device else ""
        self.worker_id = worker_id or f"{socket.gethostname()}-{pool}{dev_tag}-{os.getpid()}"
        self.reclaim_stale_seconds = reclaim_stale_seconds
        self.verify_manifest_on_start = verify_manifest_on_start
        self.context = WorkerContext(
            settings=self.settings,
            object_store=self.object_store,
            worker_id=self.worker_id,
            pool=self.pool,
            cuda_device=self.cuda_device,
        )

    async def verify_manifest(
        self,
        *,
        qdrant_index: QdrantVectorIndex | None = None,
        lock_empty: bool = True,
    ) -> None:
        """Verify stored Postgres & Qdrant manifests against active settings manifest."""
        await verify_startup_manifest(
            self.session_factory,
            self.manifest,
            qdrant_index=qdrant_index,
            lock_empty=lock_empty,
        )

    async def reclaim_interrupted(self) -> int:
        """Reset orphaned running chunks back to pending on startup."""
        if self.reclaim_stale_seconds is None:
            return 0
        async with session_scope(self.session_factory) as session:
            stale = self.reclaim_stale_seconds if self.reclaim_stale_seconds > 0 else None
            return await requeue_running(session, stale_after_seconds=stale)

    async def _release_in_fresh_session(self, chunk_ids: Sequence[UUID]) -> None:
        if not chunk_ids:
            return
        async with session_scope(self.session_factory) as session:
            await release_chunks(session, chunk_ids)

    async def drain_stage(
        self,
        handler: StageHandler,
        stats: SchedulerStats,
        *,
        stop_event: asyncio.Event | None = None,
    ) -> int:
        """Claim and drain all pending chunks for a single stage, then unload its model."""
        drained = 0
        model: Any = None
        model_loaded = False

        try:
            while stop_event is None or not stop_event.is_set():
                async with session_scope(self.session_factory) as session:
                    batch = await claim_batch(
                        session,
                        handler.name,
                        handler.stage_version,
                        limit=handler.batch_size,
                        worker_id=self.worker_id,
                    )
                if not batch:
                    break

                if not model_loaded and handler.load_model is not None:
                    model = await _maybe_await(handler.load_model())
                    model_loaded = True

                claimed_ids = [chunk.id for chunk in batch]
                chunk_media_ms = sum(
                    max(0, int((c.end_ms or 0) - (c.start_ms or 0))) for c in batch
                )
                batch_t0 = time.perf_counter()
                try:
                    async def _run_sub_batch(
                        sub_batch: list[ChunkState],
                        loaded_model: Any = model,
                    ) -> None:
                        async with session_scope(self.session_factory) as session:
                            result_ids = await handler.process_batch(
                                session, sub_batch, loaded_model, self.context
                            )
                            completed = (
                                list(result_ids)
                                if result_ids is not None
                                else [c.id for c in sub_batch]
                            )
                            for cid in completed:
                                await mark_done(session, cid)
                            stats.record_done(handler.name, len(completed))

                    await run_with_oom_backoff(batch, len(batch), _run_sub_batch)
                    drained += len(batch)
                    elapsed_ms = (time.perf_counter() - batch_t0) * 1000.0
                    self.telemetry.record_stage_rtf(
                        stage=handler.name,
                        pool=self.pool,
                        elapsed_ms=elapsed_ms,
                        media_duration_ms=max(1, chunk_media_ms) if chunk_media_ms > 0 else 1000,
                    )
                    for gpu in sample_gpu_utilization():
                        self.telemetry.record_gpu_utilization(
                            device=str(gpu["device"]),
                            utilization_pct=float(gpu["utilization_pct"]),
                            memory_used_mb=float(gpu.get("memory_used_mb") or 0.0),
                        )
                    try:
                        async with session_scope(self.session_factory) as session:
                            pending_cnt = int(
                                await session.scalar(
                                    select(func.count(ChunkState.id)).where(
                                        ChunkState.stage == handler.name,
                                        ChunkState.status == "pending",
                                    )
                                )
                                or 0
                            )
                            self.telemetry.record_queue_depth(
                                stage=handler.name,
                                pending=pending_cnt,
                            )
                    except (OSError, RuntimeError, AttributeError):
                        logger.debug("Queue depth telemetry poll skipped for stage %s", handler.name)
                except asyncio.CancelledError:
                    await self._release_in_fresh_session(claimed_ids)
                    raise
                except BaseException as exc:
                    if isinstance(exc, KeyboardInterrupt):
                        await self._release_in_fresh_session(claimed_ids)
                        raise
                    logger.exception("Stage %s batch failed", handler.name)
                    async with session_scope(self.session_factory) as session:
                        for cid in claimed_ids:
                            await mark_failed(session, cid, str(exc))
                    stats.record_failed(handler.name, len(claimed_ids))
        finally:
            if model_loaded:
                unload_res = handler.unload_model(model)
                if inspect.isawaitable(unload_res):
                    await unload_res
                model = None
            else:
                unload_vram()

        return drained

    async def run_once(self, *, stop_event: asyncio.Event | None = None) -> SchedulerStats:
        """Run one full pass across all registered stages in priority order."""
        if self.verify_manifest_on_start:
            await self.verify_manifest()
        stats = SchedulerStats()
        for stage_name in self.stage_order:
            if stop_event is not None and stop_event.is_set():
                break
            handler = self.handlers.get(stage_name)
            if handler is None:
                continue
            await self.drain_stage(handler, stats, stop_event=stop_event)
        return stats

    async def run_forever(
        self,
        *,
        poll_interval_s: float = 1.0,
        stop_event: asyncio.Event | None = None,
    ) -> SchedulerStats:
        """Continuously drain stages until `stop_event` is set or cancelled."""
        if self.verify_manifest_on_start:
            await self.verify_manifest()
        await self.reclaim_interrupted()
        total_stats = SchedulerStats()
        stopper = stop_event or asyncio.Event()

        while not stopper.is_set():
            pass_stats = await self.run_once(stop_event=stopper)
            for stage, cnt in pass_stats.processed.items():
                total_stats.record_done(stage, cnt)
            for stage, cnt in pass_stats.failed.items():
                total_stats.record_failed(stage, cnt)

            if stopper.is_set():
                break

            if sum(pass_stats.processed.values()) == 0:
                try:
                    await asyncio.wait_for(stopper.wait(), timeout=poll_interval_s)
                except TimeoutError:
                    continue

        return total_stats


async def _run_cli(
    poll_interval_s: float,
    once: bool,
    *,
    pool: str = "all",
    cuda_device: str | None = None,
    worker_id: str | None = None,
    encoder_service_url: str | None = None,
) -> None:
    if cuda_device:
        # Pin visible GPU device cleanly if integer index passed (e.g. "0" or "cuda:1")
        dev_idx = cuda_device.split(":", 1)[-1] if ":" in cuda_device else cuda_device
        if dev_idx.isdigit():
            os.environ["CUDA_VISIBLE_DEVICES"] = dev_idx

    settings = Settings()
    if encoder_service_url:
        settings.encoder_service_url = encoder_service_url

    engine = create_engine(settings.postgres_dsn)
    session_factory = create_session_factory(engine)
    object_store = create_object_store(settings)
    scheduler = StageMajorScheduler(
        session_factory,
        object_store,
        settings=settings,
        pool=pool,
        cuda_device=cuda_device,
        worker_id=worker_id,
        verify_manifest_on_start=True,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop(*_args: Any) -> None:
        loop.call_soon_threadsafe(stop_event.set)

    signals: list[signal.Signals] = [signal.SIGINT, signal.SIGTERM]
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        signals.append(sigbreak)
    for sig in signals:
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            signal.signal(sig, _request_stop)

    try:
        if once:
            await scheduler.reclaim_interrupted()
            await scheduler.run_once()
        else:
            await scheduler.run_forever(
                poll_interval_s=poll_interval_s,
                stop_event=stop_event,
            )
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-major media indexing worker")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--pool",
        choices=tuple(WORKER_POOLS.keys()),
        default="all",
        help="Resource pool stage subset (cpu-decode, gpu-audio, gpu-visual, gpu-vlm, llm-text, all)",
    )
    parser.add_argument("--cuda-device", default=None, help="Pin CUDA device index (e.g. 0, 1, cuda:0)")
    parser.add_argument("--worker-id", default=None, help="Explicit worker identity override")
    parser.add_argument("--encoder-service-url", default=None, help="Shared batched encoder URL")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(
            _run_cli(
                args.poll_interval,
                args.once,
                pool=args.pool,
                cuda_device=args.cuda_device,
                worker_id=args.worker_id,
                encoder_service_url=args.encoder_service_url,
            )
        )
    except KeyboardInterrupt:
        pass


__all__ = [
    "STAGE_ORDER",
    "WORKER_POOLS",
    "SchedulerStats",
    "StageHandler",
    "StageMajorScheduler",
    "WorkerContext",
    "default_stage_handlers",
    "is_cuda_oom_error",
    "resolve_pool_stages",
    "run_with_oom_backoff",
    "unload_vram",
]

if __name__ == "__main__":
    main()
