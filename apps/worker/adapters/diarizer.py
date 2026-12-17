from __future__ import annotations

import asyncio
import logging
import os
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

from apps.worker.adapters.asr import slice_wav_to_float32
from apps.worker.adapters.tracking import TrackedObservation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DiarizedSpan:
    speaker_id: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0


class SpeakerDiarizer(Protocol):
    async def diarize_chunk(
        self,
        audio_path: Path,
        *,
        offset_ms: int = 0,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[DiarizedSpan]: ...


class PyAnnoteDiarizerAdapter:
    """PyAnnote speaker diarization with lightweight energy-turn fallback."""

    def __init__(self, *, model_id: str = "pyannote/speaker-diarization-3.1") -> None:
        self.model_id = model_id
        self._pipeline: Any = None
        self._lock = asyncio.Lock()

    def _ensure_pipeline_sync(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from pyannote.audio import Pipeline

            token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
            pipe = Pipeline.from_pretrained(self.model_id, use_auth_token=token)
            if torch.cuda.is_available():
                pipe.to(torch.device("cuda"))
            self._pipeline = pipe
        except Exception as exc:
            logger.info("PyAnnote unavailable (%s); using energy-turn fallback", exc)
            self._pipeline = False
        return self._pipeline

    def _diarize_sync(
        self,
        audio_path: Path,
        offset_ms: int,
        start_s: float,
        duration_s: float | None,
    ) -> list[DiarizedSpan]:
        pipe = self._ensure_pipeline_sync()
        wave = slice_wav_to_float32(audio_path, start_s=start_s, duration_s=duration_s)
        if len(wave) < 1600:
            return []

        if pipe and pipe is not False:
            import torch

            tensor = torch.from_numpy(wave).unsqueeze(0)
            diarization = pipe({"waveform": tensor, "sample_rate": 16000})
            spans: list[DiarizedSpan] = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                s_ms = offset_ms + int(round(turn.start * 1000))
                e_ms = max(s_ms + 1, offset_ms + int(round(turn.end * 1000)))
                spans.append(DiarizedSpan(speaker_id=str(speaker), start_ms=s_ms, end_ms=e_ms))
            return spans

        # Lightweight energy-based speech turn fallback
        import numpy as np

        win = 8000  # 0.5s windows
        turns: list[DiarizedSpan] = []
        active_start: int | None = None
        for idx in range(0, len(wave), win):
            rms = float(np.sqrt(np.mean(wave[idx : idx + win] ** 2)))
            ts_ms = offset_ms + int(round((idx / 16000) * 1000))
            if rms > 0.015:
                if active_start is None:
                    active_start = ts_ms
            elif active_start is not None:
                turns.append(DiarizedSpan(speaker_id="SPEAKER_00", start_ms=active_start, end_ms=ts_ms))
                active_start = None
        if active_start is not None:
            end_ms = offset_ms + int(round((len(wave) / 16000) * 1000))
            turns.append(DiarizedSpan(speaker_id="SPEAKER_00", start_ms=active_start, end_ms=max(active_start + 1, end_ms)))
        return turns

    async def diarize_chunk(
        self,
        audio_path: Path,
        *,
        offset_ms: int = 0,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[DiarizedSpan]:
        async with self._lock:
            return await asyncio.to_thread(
                self._diarize_sync, audio_path, offset_ms, start_s, duration_s
            )


def match_speaker_for_span(
    start_ms: int,
    end_ms: int,
    turns: Sequence[DiarizedSpan],
) -> str | None:
    """Return speaker_id with maximum temporal overlap with [start_ms, end_ms)."""
    totals: defaultdict[str, int] = defaultdict(int)
    for t in turns:
        ov = min(end_ms, t.end_ms) - max(start_ms, t.start_ms)
        if ov > 0:
            totals[t.speaker_id] += ov
    if not totals:
        return None
    return max(totals.items(), key=lambda item: item[1])[0]


def link_speakers_to_entities(
    turns: Sequence[DiarizedSpan],
    observations: Sequence[TrackedObservation],
    track_to_entity: dict[str, UUID],
) -> dict[str, UUID]:
    """Infer speaker_id -> entity_id when a named/tracked person dominates speaker turns."""
    counts: dict[str, Counter[UUID]] = defaultdict(Counter)
    for turn in turns:
        for obs in observations:
            if obs.label != "person" or obs.track_id not in track_to_entity:
                continue
            if turn.start_ms <= obs.frame_ms < turn.end_ms:
                counts[turn.speaker_id][track_to_entity[obs.track_id]] += 1

    linked: dict[str, UUID] = {}
    for speaker_id, hist in counts.items():
        if not hist:
            continue
        best_ent, hits = hist.most_common(1)[0]
        total = sum(hist.values())
        if hits / total >= 0.6:
            linked[speaker_id] = best_ent
    return linked
