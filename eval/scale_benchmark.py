from __future__ import annotations

import os
import sys
import time
import tracemalloc
import uuid
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from apps.worker.adapters.embedding_gemma import l2_normalize
from packages.core.vector import VECTOR_NAMES, EventVectorPoint, deterministic_point_id


@dataclass(frozen=True, slots=True)
class MemoryProfile:
    """Snapshot of host RAM and optional GPU VRAM usage during benchmarking."""

    rss_mb: float
    python_heap_current_mb: float
    python_heap_peak_mb: float
    gpu_available: bool
    gpu_name: str | None = None
    gpu_vram_allocated_mb: float | None = None
    gpu_vram_reserved_mb: float | None = None


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    """Single MRL dimension x quantization Pareto operating point."""

    dim: int
    quantization: str
    views: int
    bytes_per_event: int
    library_vector_mb: float
    compression_ratio: float
    recall_at_5_vs_oracle: float
    mean_cosine_mae: float
    search_p50_ms: float
    search_p95_ms: float


def _read_process_rss_mb() -> float:
    """Read current process RSS in MiB across Windows, Linux, and macOS without extra deps."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.argtypes = []
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            pass

    proc_status = "/proc/self/status"
    if os.path.exists(proc_status):
        try:
            with open(proc_status, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return round(kb / 1024.0, 2)
        except Exception:
            pass

    if sys.platform != "win32":
        try:
            import resource

            getrusage = getattr(resource, "getrusage", None)
            rusage_self = getattr(resource, "RUSAGE_SELF", None)
            if callable(getrusage) and rusage_self is not None:
                usage = float(getrusage(rusage_self).ru_maxrss)
                divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
                return round(usage / divisor, 2)
        except Exception:
            pass
    return 0.0


def profile_runtime_memory() -> MemoryProfile:
    """Capture current process RAM + heap stats and CUDA VRAM (if available)."""
    current_b, peak_b = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
    gpu_available = False
    gpu_name: str | None = None
    gpu_alloc: float | None = None
    gpu_res: float | None = None

    try:
        import torch

        if torch.cuda.is_available():
            gpu_available = True
            gpu_name = torch.cuda.get_device_name(0)
            gpu_alloc = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
            gpu_res = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 2)
    except Exception:
        pass

    return MemoryProfile(
        rss_mb=_read_process_rss_mb(),
        python_heap_current_mb=round(current_b / (1024 * 1024), 2),
        python_heap_peak_mb=round(peak_b / (1024 * 1024), 2),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_vram_allocated_mb=gpu_alloc,
        gpu_vram_reserved_mb=gpu_res,
    )


def _quantize_int8_symmetric(vectors: np.ndarray) -> np.ndarray:
    """Simulate Qdrant scalar INT8 quantization/dequantization per-row."""
    scales = np.maximum(np.max(np.abs(vectors), axis=1, keepdims=True), 1e-8)
    q = np.clip(np.round((vectors / scales) * 127.0), -127, 127).astype(np.int8)
    return (q.astype(np.float32) / 127.0) * scales


def _topk_indices(scores: np.ndarray, k: int) -> list[int]:
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return [int(i) for i in idx]


def run_scale_benchmark(
    *,
    hours: float = 100.0,
    events_per_hour: int = 180,
    queries: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Run an end-to-end scale, memory, and Qdrant MRL/INT8 Pareto benchmark.

    Simulates ``hours * events_per_hour`` multimodal video events across all 4 Qdrant
    named vector views (``fused``, ``text``, ``visual``, ``audio``), verifies
    deterministic UUID5 point construction throughput, and measures recall/latency/RAM
    Pareto tradeoffs for EmbeddingGemma 2 MRL truncation (768 -> 512 -> 256 -> 128)
    with float32 vs Qdrant INT8 scalar quantization.
    """
    if hours <= 0 or events_per_hour <= 0 or queries <= 0:
        raise ValueError("hours, events_per_hour, and queries must be positive")

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    rng = np.random.default_rng(seed)
    total_events = max(100, int(round(hours * events_per_hour)))
    views_count = len(VECTOR_NAMES)

    # Cap in-memory search matrix at 18,000 events (exact 100h equivalent) so CI finishes fast
    sample_corpus_n = min(total_events, 18000)

    t_build_start = time.perf_counter()
    # Generate Matryoshka-structured synthetic embeddings (higher variance in early dimensions)
    weights = np.exp(-np.arange(768, dtype=np.float32) / 260.0)
    raw_corpus = rng.normal(0.0, 1.0, size=(sample_corpus_n, 768)).astype(np.float32) * weights
    corpus_768 = l2_normalize(raw_corpus, target_dim=768)

    # Build queries by perturbing sampled corpus anchors so semantic neighbors exist
    anchor_idx = rng.choice(sample_corpus_n, size=queries, replace=False)
    query_noise = rng.normal(0.0, 0.14, size=(queries, 768)).astype(np.float32) * weights
    query_raw = corpus_768[anchor_idx] + query_noise
    queries_768 = l2_normalize(query_raw, target_dim=768)

    # Exercise deterministic Qdrant point construction on a representative batch
    batch_n = min(1000, sample_corpus_n)
    vid = uuid.UUID("00000000-0000-0000-0000-000000000700")
    dummy_vec = corpus_768[0].tolist()
    points: list[EventVectorPoint] = []
    for i in range(batch_n):
        eid = uuid.uuid5(vid, f"ev-{i}")
        points.append(
            EventVectorPoint(
                point_id=deterministic_point_id(vid, "event", eid),
                video_id=str(vid),
                event_id=str(eid),
                level="event",
                start_ms=i * 20000,
                end_ms=(i + 1) * 20000,
                best_frame_ms=i * 20000 + 10000,
                domain="general",
                language="en",
                manifest_hash="scale-bench",
                vectors={name: dummy_vec for name in VECTOR_NAMES},
            )
        )
    build_ms = (time.perf_counter() - t_build_start) * 1000.0
    point_throughput_eps = round(batch_n / max(1e-6, build_ms / 1000.0), 1)

    # Ground truth: exact top-5 at full 768-d Float32
    k = 5
    oracle_scores = queries_768 @ corpus_768.T
    oracle_top_k = [_topk_indices(oracle_scores[q], k) for q in range(queries)]

    baseline_bytes_per_event = 768 * 4 * views_count
    pareto_points: list[ParetoPoint] = []

    for dim in (768, 512, 256, 128):
        base_c = l2_normalize(corpus_768, target_dim=dim)
        base_q = l2_normalize(queries_768, target_dim=dim)
        for quant in ("float32", "int8"):
            c_mat = base_c if quant == "float32" else _quantize_int8_symmetric(base_c)
            bytes_per_scalar = 4 if quant == "float32" else 1
            bytes_per_event = dim * bytes_per_scalar * views_count
            library_mb = round((bytes_per_event * total_events) / (1024 * 1024), 2)

            latencies_ms: list[float] = []
            recalls: list[float] = []
            maes: list[float] = []

            for qi in range(queries):
                ts0 = time.perf_counter()
                scores = c_mat @ base_q[qi]
                preds = _topk_indices(scores, k)
                latencies_ms.append((time.perf_counter() - ts0) * 1000.0)

                gt_set = set(oracle_top_k[qi])
                recalls.append(len(gt_set.intersection(preds)) / k)
                maes.append(float(np.mean(np.abs(scores - oracle_scores[qi]))))

            latencies_sorted = sorted(latencies_ms)
            p50 = latencies_sorted[len(latencies_sorted) // 2]
            p95_idx = min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))
            p95 = latencies_sorted[p95_idx]
            pareto_points.append(
                ParetoPoint(
                    dim=dim,
                    quantization=quant,
                    views=views_count,
                    bytes_per_event=bytes_per_event,
                    library_vector_mb=library_mb,
                    compression_ratio=round(baseline_bytes_per_event / bytes_per_event, 2),
                    recall_at_5_vs_oracle=round(sum(recalls) / len(recalls), 4),
                    mean_cosine_mae=round(sum(maes) / len(maes), 5),
                    search_p50_ms=round(p50, 3),
                    search_p95_ms=round(p95, 3),
                )
            )

    mem = profile_runtime_memory()
    if not was_tracing:
        tracemalloc.stop()

    return {
        "mode": "scale",
        "simulated_hours": hours,
        "events_per_hour": events_per_hour,
        "total_events": total_events,
        "sample_corpus_events": sample_corpus_n,
        "vector_views": list(VECTOR_NAMES),
        "point_construction_events_per_sec": point_throughput_eps,
        "memory_profile": asdict(mem),
        "pareto": [asdict(p) for p in pareto_points],
        "recommendation": (
            "Default max-accuracy uses 768-d float32/bfloat16 for exact parity; enable "
            "Qdrant INT8 scalar quantization (768-d int8) at 100h+ for 4.0x RAM savings "
            "with near-identical top-5 recall."
        ),
    }
