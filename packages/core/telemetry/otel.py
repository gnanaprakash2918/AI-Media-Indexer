from __future__ import annotations

import logging
import math
import subprocess
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

logger = logging.getLogger(__name__)


def percentile_ms(samples: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (e.g. p50, p95) over millisecond samples."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return round(float(ordered[0]), 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    val = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
    return round(float(val), 3)


def sample_gpu_utilization() -> list[dict[str, Any]]:
    """Return per-GPU utilization (%) and memory stats using PyTorch or nvidia-smi fallback."""
    devices: list[dict[str, Any]] = []
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                util_pct: float = 0.0
                if hasattr(torch.cuda, "utilization"):
                    try:
                        util_pct = float(torch.cuda.utilization(idx))
                    except (RuntimeError, ValueError, OSError):
                        util_pct = 0.0
                free_b, total_b = torch.cuda.mem_get_info(idx)
                devices.append(
                    {
                        "device": f"cuda:{idx}",
                        "utilization_pct": util_pct,
                        "memory_used_mb": round((total_b - free_b) / (1024 * 1024), 2),
                        "memory_total_mb": round(total_b / (1024 * 1024), 2),
                    }
                )
            if devices:
                return devices
    except ImportError:
        pass

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    devices.append(
                        {
                            "device": f"cuda:{parts[0]}",
                            "utilization_pct": float(parts[1]),
                            "memory_used_mb": float(parts[2]),
                            "memory_total_mb": float(parts[3]),
                        }
                    )
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    return devices


@dataclass(slots=True)
class _StageRtfBucket:
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    last_rtf: float = 0.0
    total_chunks: int = 0


class TelemetryManager:
    """OpenTelemetry SDK instrumentation for worker RTF, GPU util, queue depth, and search p50/p95."""

    def __init__(
        self,
        *,
        service_name: str = "ai-media-indexer",
        otlp_endpoint: str | None = None,
    ) -> None:
        self.service_name = service_name
        self.otlp_endpoint = otlp_endpoint
        self._lock = threading.Lock()
        self._search_latencies: dict[str, deque[float]] = {}
        self._stage_rtfs: dict[str, _StageRtfBucket] = {}
        self._queue_depths: dict[str, dict[str, int]] = {}
        self._gpu_util: dict[str, dict[str, float]] = {}

        resource = Resource.create({"service.name": service_name})
        self.metric_reader = InMemoryMetricReader()
        readers: list[Any] = [self.metric_reader]
        self.tracer_provider = TracerProvider(resource=resource)

        if otlp_endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                    OTLPMetricExporter,
                )
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )

                readers.append(
                    PeriodicExportingMetricReader(
                        OTLPMetricExporter(endpoint=f"{otlp_endpoint.rstrip('/')}/v1/metrics")
                    )
                )
                self.tracer_provider.add_span_processor(
                    BatchSpanProcessor(
                        OTLPSpanExporter(endpoint=f"{otlp_endpoint.rstrip('/')}/v1/traces")
                    )
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.warning("OTLP exporter initialization skipped: %s", exc)

        self.meter_provider = MeterProvider(resource=resource, metric_readers=readers)
        self.tracer = self.tracer_provider.get_tracer(service_name)
        self.meter = self.meter_provider.get_meter(service_name)

        self._stage_rtf_hist = self.meter.create_histogram(
            "worker.stage.rtf",
            unit="1",
            description="Stage wall-clock time divided by media duration (Real-Time Factor)",
        )
        self._search_latency_hist = self.meter.create_histogram(
            "search.latency_ms",
            unit="ms",
            description="End-to-end search query latency in milliseconds",
        )
        self._gpu_util_hist = self.meter.create_histogram(
            "worker.gpu.utilization",
            unit="%",
            description="Observed GPU compute utilization percentage",
        )
        self._queue_depth_gauge = self.meter.create_up_down_counter(
            "worker.queue.depth",
            unit="chunks",
            description="Observed pending/running chunk queue depth",
        )

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None) -> Any:
        with self.tracer.start_as_current_span(name) as sp:
            if attributes:
                for k, v in attributes.items():
                    if v is not None:
                        sp.set_attribute(k, v)
            yield sp

    def record_stage_rtf(
        self,
        *,
        stage: str,
        pool: str,
        elapsed_ms: float,
        media_duration_ms: int,
    ) -> float:
        rtf = (
            float(elapsed_ms) / float(media_duration_ms)
            if media_duration_ms > 0
            else 0.0
        )
        self._stage_rtf_hist.record(rtf, {"stage": stage, "pool": pool})
        with self._lock:
            bucket = self._stage_rtfs.setdefault(stage, _StageRtfBucket())
            bucket.samples.append(rtf)
            bucket.last_rtf = rtf
            bucket.total_chunks += 1
        return round(rtf, 6)

    def record_gpu_utilization(
        self,
        *,
        device: str,
        utilization_pct: float,
        memory_used_mb: float | None = None,
    ) -> None:
        self._gpu_util_hist.record(float(utilization_pct), {"device": device})
        with self._lock:
            self._gpu_util[device] = {
                "utilization_pct": round(float(utilization_pct), 2),
                "memory_used_mb": round(float(memory_used_mb or 0.0), 2),
                "updated_at": time.time(),
            }

    def record_queue_depth(self, *, stage: str, pending: int, running: int = 0) -> None:
        with self._lock:
            prev = self._queue_depths.get(stage, {"pending": 0, "running": 0})
            delta = (pending + running) - (prev["pending"] + prev["running"])
            self._queue_depths[stage] = {
                "pending": max(0, int(pending)),
                "running": max(0, int(running)),
            }
        if delta != 0:
            self._queue_depth_gauge.add(delta, {"stage": stage})

    def record_search_latency(self, *, route: str, latency_ms: float) -> None:
        val = max(0.0, float(latency_ms))
        self._search_latency_hist.record(val, {"route": route})
        with self._lock:
            buf = self._search_latencies.setdefault(route, deque(maxlen=1000))
            buf.append(val)

    def snapshot(self, *, refresh_gpu: bool = False) -> dict[str, Any]:
        if refresh_gpu:
            for item in sample_gpu_utilization():
                self.record_gpu_utilization(
                    device=str(item["device"]),
                    utilization_pct=float(item["utilization_pct"]),
                    memory_used_mb=float(item.get("memory_used_mb") or 0.0),
                )

        with self._lock:
            all_search: list[float] = []
            by_route: dict[str, dict[str, Any]] = {}
            for route, vals in self._search_latencies.items():
                lst = list(vals)
                all_search.extend(lst)
                by_route[route] = {
                    "count": len(lst),
                    "p50_ms": percentile_ms(lst, 50.0),
                    "p95_ms": percentile_ms(lst, 95.0),
                }
            stage_rtf = {
                st: {
                    "count": b.total_chunks,
                    "last_rtf": round(b.last_rtf, 6),
                    "mean_rtf": round(sum(b.samples) / len(b.samples), 6) if b.samples else 0.0,
                }
                for st, b in self._stage_rtfs.items()
            }
            queue_depth = {st: dict(v) for st, v in self._queue_depths.items()}
            gpu_util = {dev: dict(v) for dev, v in self._gpu_util.items()}

        metrics_data = self.metric_reader.get_metrics_data()
        otel_metric_names: list[str] = []
        if metrics_data is not None:
            for rm in metrics_data.resource_metrics:
                for sm in rm.scope_metrics:
                    for m in sm.metrics:
                        otel_metric_names.append(m.name)

        return {
            "service": self.service_name,
            "otel_metrics": sorted(set(otel_metric_names)),
            "stage_rtf": stage_rtf,
            "gpu_utilization": gpu_util,
            "queue_depth": queue_depth,
            "search_latency": {
                "count": len(all_search),
                "p50_ms": percentile_ms(all_search, 50.0),
                "p95_ms": percentile_ms(all_search, 95.0),
                "by_route": by_route,
            },
        }

    def to_prometheus_text(self) -> str:
        snap = self.snapshot(refresh_gpu=False)
        lines: list[str] = []
        for st, rtf in snap["stage_rtf"].items():
            lines.append(f'worker_stage_rtf{{stage="{st}"}} {rtf["last_rtf"]}')
        for dev, gpu in snap["gpu_utilization"].items():
            lines.append(f'worker_gpu_utilization_pct{{device="{dev}"}} {gpu["utilization_pct"]}')
        for st, q in snap["queue_depth"].items():
            lines.append(f'worker_queue_depth{{stage="{st}",state="pending"}} {q["pending"]}')
            lines.append(f'worker_queue_depth{{stage="{st}",state="running"}} {q["running"]}')
        sl = snap["search_latency"]
        lines.append(f'search_latency_p50_ms {sl["p50_ms"]}')
        lines.append(f'search_latency_p95_ms {sl["p95_ms"]}')
        return "\n".join(lines) + ("\n" if lines else "")


_GLOBAL_TELEMETRY: TelemetryManager | None = None


def get_telemetry(
    app_state: Any = None,
    *,
    service_name: str = "ai-media-indexer",
    otlp_endpoint: str | None = None,
) -> TelemetryManager:
    global _GLOBAL_TELEMETRY
    if app_state is not None:
        existing: TelemetryManager | None = getattr(app_state, "telemetry", None)
        if existing is not None:
            return existing
        mgr = TelemetryManager(service_name=service_name, otlp_endpoint=otlp_endpoint)
        app_state.telemetry = mgr
        return mgr
    if _GLOBAL_TELEMETRY is None:
        _GLOBAL_TELEMETRY = TelemetryManager(
            service_name=service_name,
            otlp_endpoint=otlp_endpoint,
        )
    return _GLOBAL_TELEMETRY
