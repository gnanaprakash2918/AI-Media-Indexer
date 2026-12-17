from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
INDIC_LANGS = {"ta", "hi", "te", "ml", "kn", "mr", "bn", "gu", "pa"}


@dataclass(frozen=True, slots=True)
class TranscriptWord:
    start_ms: int
    end_ms: int
    word: str
    probability: float = 1.0


@dataclass(frozen=True, slots=True)
class TranscriptSegmentResult:
    start_ms: int
    end_ms: int
    text: str
    language: str = "en"
    confidence: float = 1.0
    words: list[TranscriptWord] = field(default_factory=list)


class ASREngine(Protocol):
    """Protocol for chunked VAD + ASR transcription."""

    async def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        offset_ms: int = 0,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[TranscriptSegmentResult]: ...


def slice_wav_to_float32(
    wav_path: Path,
    *,
    start_s: float = 0.0,
    duration_s: float | None = None,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Read a slice of a 16kHz mono PCM WAV file into float32 [-1, 1]."""
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        start_frame = min(n_frames, max(0, int(round(start_s * sr))))
        max_frames = n_frames - start_frame
        take_frames = max_frames if duration_s is None else min(max_frames, max(0, int(round(duration_s * sr))))
        wf.setpos(start_frame)
        raw = wf.readframes(take_frames)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != sample_rate and len(arr) > 0:
        # Lightweight linear resample fallback if input wasn't 16kHz
        target_len = max(1, int(round(len(arr) * sample_rate / sr)))
        arr = np.interp(
            np.linspace(0, len(arr) - 1, target_len),
            np.arange(len(arr)),
            arr,
        ).astype(np.float32)
    return arr


class FasterWhisperASRAdapter:
    """Fast Silero-VAD + faster-whisper large-v3-turbo with selective Tamil/Indic routing."""

    def __init__(
        self,
        *,
        model_size: str = "large-v3-turbo",
        compute_type: str = "int8_float16",
        device: str = "auto",
        enable_indic_router: bool = True,
        indic_model_id: str = "ai4bharat/indicconformer_stt_ta",
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.enable_indic_router = enable_indic_router
        self.indic_model_id = indic_model_id
        self._whisper: Any = None
        self._indic_pipe: Any = None
        self._lock = asyncio.Lock()

    def _ensure_whisper_sync(self) -> Any:
        if self._whisper is not None:
            return self._whisper
        from faster_whisper import WhisperModel

        dev = self.device
        ctype = self.compute_type
        if dev == "auto":
            try:
                import torch

                dev = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                dev = "cpu"
        if dev == "cpu" and "float16" in ctype:
            ctype = "int8"

        logger.info("Loading faster-whisper %s (%s on %s)", self.model_size, ctype, dev)
        self._whisper = WhisperModel(self.model_size, device=dev, compute_type=ctype)
        return self._whisper

    def _try_indic_refine(self, audio_slice: np.ndarray, lang: str) -> str | None:
        if not self.enable_indic_router or len(audio_slice) < 1600:
            return None
        try:
            if self._indic_pipe is None:
                from transformers import pipeline

                self._indic_pipe = pipeline(
                    "automatic-speech-recognition",
                    model=self.indic_model_id,
                    trust_remote_code=True,
                )
            out = self._indic_pipe({"raw": audio_slice, "sampling_rate": 16000})
            text = (out.get("text") or "").strip() if isinstance(out, dict) else ""
            return text or None
        except Exception as exc:
            logger.debug("IndicConformer refinement unavailable (%s): %s", lang, exc)
            return None

    def _transcribe_sync(
        self,
        audio_path: Path,
        offset_ms: int,
        start_s: float,
        duration_s: float | None,
    ) -> list[TranscriptSegmentResult]:
        model = self._ensure_whisper_sync()
        wave_arr = slice_wav_to_float32(audio_path, start_s=start_s, duration_s=duration_s)
        if len(wave_arr) < 1600:
            return []

        segments_iter, info = model.transcribe(
            wave_arr,
            vad_filter=True,
            word_timestamps=True,
            beam_size=3,
        )
        detected_lang = getattr(info, "language", "en") or "en"
        results: list[TranscriptSegmentResult] = []
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            seg_start = offset_ms + int(round(seg.start * 1000))
            seg_end = max(seg_start + 1, offset_ms + int(round(seg.end * 1000)))
            words = [
                TranscriptWord(
                    start_ms=offset_ms + int(round(w.start * 1000)),
                    end_ms=max(
                        offset_ms + int(round(w.start * 1000)) + 1,
                        offset_ms + int(round(w.end * 1000)),
                    ),
                    word=w.word.strip(),
                    probability=float(getattr(w, "probability", 1.0)),
                )
                for w in (getattr(seg, "words", None) or [])
                if getattr(w, "word", "").strip()
            ]
            lang = "ta" if _TAMIL_RE.search(text) else detected_lang
            if lang in INDIC_LANGS:
                s_idx = max(0, int(seg.start * 16000))
                e_idx = min(len(wave_arr), int(seg.end * 16000))
                refined = self._try_indic_refine(wave_arr[s_idx:e_idx], lang)
                if refined:
                    text = refined
            results.append(
                TranscriptSegmentResult(
                    start_ms=seg_start,
                    end_ms=seg_end,
                    text=text,
                    language=lang,
                    confidence=float(getattr(seg, "avg_logprob", 0.0) + 1.0),
                    words=words,
                )
            )
        return results

    async def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        offset_ms: int = 0,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> list[TranscriptSegmentResult]:
        async with self._lock:
            return await asyncio.to_thread(
                self._transcribe_sync, audio_path, offset_ms, start_s, duration_s
            )
