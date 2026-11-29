from __future__ import annotations

import asyncio
import gc
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

ASR_MODEL_ID = "large-v3-turbo"
ASR_SAMPLE_RATE = 16000


def _load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample_width={sample_width}")

    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if sample_rate != ASR_SAMPLE_RATE and pcm.size > 0:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        gcd = math.gcd(ASR_SAMPLE_RATE, sample_rate)
        pcm = resample_poly(pcm, ASR_SAMPLE_RATE // gcd, sample_rate // gcd).astype(
            np.float32
        )
    return pcm


class FasterWhisperASRAdapter:
    """faster-whisper large-v3-turbo (int8) with Silero VAD, word timestamps, and per-segment language ID."""

    def __init__(
        self,
        *,
        model_name: str = ASR_MODEL_ID,
        device: str | None = None,
        compute_type: str = "int8",
        vad_filter: bool = True,
        word_timestamps: bool = True,
        detect_per_segment_language: bool = True,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self.word_timestamps = word_timestamps
        self.detect_per_segment_language = detect_per_segment_language
        self._model = model

    def load(self) -> None:
        """Load the faster-whisper WhisperModel onto target device."""
        if self._model is not None:
            return

        from faster_whisper import WhisperModel  # type: ignore[import-untyped]

        target_device = self.device
        if target_device is None:
            try:
                import torch

                target_device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                target_device = "cpu"

        self._model = WhisperModel(
            self.model_name,
            device=target_device,
            compute_type=self.compute_type,
        )

    def unload(self) -> None:
        """Release the faster-whisper model and clear CUDA cache."""
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _detect_segment_language(
        self,
        waveform: np.ndarray | None,
        start_s: float,
        end_s: float,
        fallback_lang: str | None,
    ) -> str | None:
        if (
            not self.detect_per_segment_language
            or waveform is None
            or waveform.size == 0
            or not hasattr(self._model, "detect_language")
        ):
            return fallback_lang

        s_idx = max(0, int(start_s * ASR_SAMPLE_RATE))
        e_idx = min(waveform.size, int(end_s * ASR_SAMPLE_RATE))
        if e_idx - s_idx < int(0.4 * ASR_SAMPLE_RATE):
            return fallback_lang

        seg_audio = np.ascontiguousarray(waveform[s_idx:e_idx], dtype=np.float32)
        try:
            detected = self._model.detect_language(seg_audio)
            if isinstance(detected, tuple) and detected:
                return str(detected[0])
            if isinstance(detected, str):
                return detected
        except (RuntimeError, ValueError, OSError):
            return fallback_lang
        return fallback_lang

    def transcribe_audio(
        self,
        audio: str | Path | np.ndarray,
        *,
        language: str | None = None,
        offset_ms: int = 0,
    ) -> list[dict[str, Any]]:
        """Transcribe an audio path or 16 kHz mono float32 waveform."""
        self.load()
        assert self._model is not None

        waveform: np.ndarray | None = None
        model_input: str | np.ndarray
        if isinstance(audio, np.ndarray):
            waveform = np.ascontiguousarray(audio, dtype=np.float32)
            if waveform.size == 0:
                return []
            model_input = waveform
        else:
            audio_path = Path(audio)
            model_input = str(audio_path)
            if self.detect_per_segment_language and language is None and audio_path.suffix.lower() == ".wav":
                try:
                    waveform = _load_wav_16k(audio_path)
                except (wave.Error, ValueError, OSError):
                    waveform = None

        segments_iter, info = self._model.transcribe(
            model_input,
            language=language,
            vad_filter=self.vad_filter,
            word_timestamps=self.word_timestamps,
        )
        default_lang = language or getattr(info, "language", None)

        results: list[dict[str, Any]] = []
        for seg in segments_iter:
            text = str(getattr(seg, "text", "")).strip()
            if not text:
                continue
            start_s = float(getattr(seg, "start", 0.0))
            end_s = max(start_s, float(getattr(seg, "end", start_s)))
            start_ms = offset_ms + max(0, round(start_s * 1000))
            end_ms = offset_ms + max(round(start_s * 1000), round(end_s * 1000))

            seg_lang = getattr(seg, "language", None)
            if seg_lang is None:
                if language is not None:
                    seg_lang = language
                else:
                    seg_lang = self._detect_segment_language(
                        waveform, start_s, end_s, default_lang
                    )

            avg_logprob = getattr(seg, "avg_logprob", None)
            confidence = (
                float(min(1.0, max(0.0, math.exp(avg_logprob))))
                if avg_logprob is not None
                else None
            )

            words_out: list[dict[str, Any]] = []
            for word in getattr(seg, "words", None) or []:
                w_text = str(getattr(word, "word", "")).strip()
                if not w_text:
                    continue
                w_start_s = float(getattr(word, "start", start_s))
                w_end_s = max(w_start_s, float(getattr(word, "end", w_start_s)))
                w_prob = getattr(word, "probability", None)
                words_out.append(
                    {
                        "start_ms": offset_ms + max(0, round(w_start_s * 1000)),
                        "end_ms": offset_ms + max(round(w_start_s * 1000), round(w_end_s * 1000)),
                        "text": w_text,
                        "confidence": float(w_prob) if w_prob is not None else None,
                    }
                )

            results.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": text,
                    "language": seg_lang,
                    "confidence": confidence,
                    "words": words_out,
                }
            )
        return results

    async def transcribe(
        self, audio_path: str, language: str | None = None
    ) -> list[dict[str, Any]]:
        """ASR protocol method."""
        return await asyncio.to_thread(
            self.transcribe_audio, audio_path, language=language
        )


__all__ = ["ASR_MODEL_ID", "ASR_SAMPLE_RATE", "FasterWhisperASRAdapter"]
