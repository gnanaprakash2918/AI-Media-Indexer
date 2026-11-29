from __future__ import annotations

import asyncio
import gc
import io
import math
import wave
from dataclasses import dataclass, field
from typing import Any

import numpy as np

AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
CLAP_MODEL_ID = "laion/clap-htsat-unfused"
AST_SAMPLE_RATE = 16000
CLAP_SAMPLE_RATE = 48000
CLAP_EMBED_DIM = 512


def _categorize_audioset_label(label: str) -> str:
    low = label.lower()
    if any(k in low for k in ("speech", "talk", "conversation", "narration", "singing", "shout", "whisper")):
        return "speech"
    if any(k in low for k in ("music", "instrument", "piano", "guitar", "drum", "song", "melody")):
        return "music"
    if any(k in low for k in ("silence", "noise", "hum", "hiss", "wind", "rain", "ambient", "traffic")):
        return "ambient"
    return "sfx"


def _wav_bytes_to_16k(audio_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV bytes, got sample_width={width}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if sr != AST_SAMPLE_RATE and pcm.size > 0:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]

        gcd = math.gcd(AST_SAMPLE_RATE, sr)
        pcm = resample_poly(pcm, AST_SAMPLE_RATE // gcd, sr // gcd).astype(np.float32)
    return pcm


def _resample_to_48k(waveform: np.ndarray, src_sr: int) -> np.ndarray:
    if src_sr == CLAP_SAMPLE_RATE or waveform.size == 0:
        return np.asarray(waveform, dtype=np.float32)
    from scipy.signal import resample_poly  # type: ignore[import-untyped]

    gcd = math.gcd(CLAP_SAMPLE_RATE, src_sr)
    return resample_poly(
        waveform, CLAP_SAMPLE_RATE // gcd, src_sr // gcd
    ).astype(np.float32)


def _l2_normalize_fp16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    if f32.ndim == 1:
        f32 = f32[None, :]
    norms = np.maximum(np.linalg.norm(f32, axis=-1, keepdims=True), 1e-12)
    return (f32 / norms).astype(np.float16)


@dataclass(frozen=True, slots=True)
class AudioTagWindow:
    start_ms: int
    end_ms: int
    label: str
    category: str
    confidence: float
    window_idx: int


@dataclass(slots=True)
class AudioEventsResult:
    tags: list[AudioTagWindow] = field(default_factory=list)
    embeddings: np.ndarray = field(
        default_factory=lambda: np.empty((0, CLAP_EMBED_DIM), dtype=np.float16)
    )
    window_spans_ms: list[tuple[int, int]] = field(default_factory=list)


class AudioEventsAdapter:
    """AudioSet AST tagger + CLAP 512-d fp16 audio encoder."""

    def __init__(
        self,
        *,
        ast_model_name: str = AST_MODEL_ID,
        clap_model_name: str = CLAP_MODEL_ID,
        device: str | None = None,
        precision: str = "fp16",
        window_s: float = 2.0,
        hop_s: float = 2.0,
        tag_threshold: float = 0.15,
        top_k: int = 5,
        clap_dim: int = CLAP_EMBED_DIM,
        ast_processor: Any = None,
        ast_model: Any = None,
        clap_processor: Any = None,
        clap_model: Any = None,
    ) -> None:
        self.ast_model_name = ast_model_name
        self.clap_model_name = clap_model_name
        self.device = device
        self.precision = precision
        self.window_s = max(0.5, window_s)
        self.hop_s = max(0.5, hop_s)
        self.tag_threshold = tag_threshold
        self.top_k = max(1, top_k)
        self.clap_dim = clap_dim
        self._ast_processor = ast_processor
        self._ast_model = ast_model
        self._clap_processor = clap_processor
        self._clap_model = clap_model
        self._resolved_device: str | None = device

    def load(self) -> None:
        """Load AST and CLAP models onto target device."""
        if (
            self._ast_model is not None
            and self._ast_processor is not None
            and self._clap_model is not None
            and self._clap_processor is not None
        ):
            return

        import torch
        from transformers import (
            ASTFeatureExtractor,
            ASTForAudioClassification,
            ClapModel,
            ClapProcessor,
        )

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = self.precision == "fp16" and target_device.startswith("cuda")
        torch_dtype = torch.float16 if use_fp16 else torch.float32

        if self._ast_processor is None:
            self._ast_processor = ASTFeatureExtractor.from_pretrained(self.ast_model_name)
        if self._ast_model is None:
            self._ast_model = ASTForAudioClassification.from_pretrained(
                self.ast_model_name,
                dtype=torch_dtype,
            )
            self._ast_model.to(target_device)
            self._ast_model.eval()

        if self._clap_processor is None:
            self._clap_processor = ClapProcessor.from_pretrained(self.clap_model_name)
        if self._clap_model is None:
            self._clap_model = ClapModel.from_pretrained(
                self.clap_model_name,
                dtype=torch_dtype,
            )
            self._clap_model.to(target_device)
            self._clap_model.eval()

        self._resolved_device = target_device

    def unload(self) -> None:
        """Release AST and CLAP models and clear CUDA cache."""
        self._ast_model = None
        self._ast_processor = None
        self._clap_model = None
        self._clap_processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _slice_windows(
        self, waveform_16k: np.ndarray, offset_ms: int
    ) -> list[tuple[int, int, np.ndarray]]:
        total = waveform_16k.size
        if total == 0:
            return []
        win_samples = round(self.window_s * AST_SAMPLE_RATE)
        hop_samples = round(self.hop_s * AST_SAMPLE_RATE)
        windows: list[tuple[int, int, np.ndarray]] = []
        pos = 0
        while pos < total:
            end = min(total, pos + win_samples)
            if end - pos < int(0.25 * AST_SAMPLE_RATE) and windows:
                break
            slice_arr = waveform_16k[pos:end]
            if slice_arr.size < win_samples:
                slice_arr = np.pad(slice_arr, (0, win_samples - slice_arr.size))
            start_ms = offset_ms + round(pos * 1000 / AST_SAMPLE_RATE)
            end_ms = offset_ms + round(end * 1000 / AST_SAMPLE_RATE)
            if end_ms > start_ms:
                windows.append((start_ms, end_ms, slice_arr.astype(np.float32)))
            if end >= total:
                break
            pos += hop_samples
        return windows

    def _run_ast_window(self, window_16k: np.ndarray) -> list[tuple[str, float]]:
        import torch

        assert self._ast_processor is not None
        assert self._ast_model is not None

        target_device = self._resolved_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        try:
            model_dtype = next(self._ast_model.parameters()).dtype
        except (StopIteration, AttributeError):
            model_dtype = torch.float32

        encoded = self._ast_processor(
            window_16k, sampling_rate=AST_SAMPLE_RATE, return_tensors="pt"
        )
        inputs = {
            k: (
                v.to(device=target_device, dtype=model_dtype)
                if hasattr(v, "to") and v.is_floating_point()
                else v.to(device=target_device) if hasattr(v, "to") else v
            )
            for k, v in encoded.items()
        }
        with torch.inference_mode():
            logits = self._ast_model(**inputs).logits[0].float().cpu()
            probs = torch.sigmoid(logits).numpy()

        id2label = getattr(getattr(self._ast_model, "config", None), "id2label", {}) or {}
        top_indices = np.argsort(probs)[::-1][: self.top_k]
        hits: list[tuple[str, float]] = []
        for idx in top_indices:
            prob = float(probs[int(idx)])
            if prob < self.tag_threshold:
                continue
            label = str(id2label.get(int(idx), id2label.get(str(int(idx)), f"class_{int(idx)}")))
            hits.append((label, prob))
        return hits

    def _run_clap_window(self, window_16k: np.ndarray) -> np.ndarray:
        import torch

        assert self._clap_processor is not None
        assert self._clap_model is not None

        target_device = self._resolved_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        try:
            model_dtype = next(self._clap_model.parameters()).dtype
        except (StopIteration, AttributeError):
            model_dtype = torch.float32

        win_48k = _resample_to_48k(window_16k, AST_SAMPLE_RATE)
        encoded = self._clap_processor(
            audio=win_48k, sampling_rate=CLAP_SAMPLE_RATE, return_tensors="pt"
        )
        inputs = {
            k: (
                v.to(device=target_device, dtype=model_dtype)
                if hasattr(v, "to") and v.is_floating_point()
                else v.to(device=target_device) if hasattr(v, "to") else v
            )
            for k, v in encoded.items()
        }
        with torch.inference_mode():
            if hasattr(self._clap_model, "get_audio_features"):
                out = self._clap_model.get_audio_features(**inputs)
            else:
                out = self._clap_model(**inputs)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                out = out.pooler_output
            elif hasattr(out, "audio_embeds") and out.audio_embeds is not None:
                out = out.audio_embeds
            elif isinstance(out, (tuple, list)):
                out = out[0]
            arr = (
                out.detach().float().cpu().numpy()
                if hasattr(out, "detach")
                else np.asarray(out, dtype=np.float32)
            )
        return _l2_normalize_fp16(arr)[0]

    def analyze_waveform(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = AST_SAMPLE_RATE,
        offset_ms: int = 0,
    ) -> AudioEventsResult:
        """Compute windowed AudioSet tags and 512-d fp16 CLAP vectors for a waveform."""
        arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return AudioEventsResult()
        if sample_rate != AST_SAMPLE_RATE:
            from scipy.signal import resample_poly  # type: ignore[import-untyped]

            gcd = math.gcd(AST_SAMPLE_RATE, sample_rate)
            arr = resample_poly(arr, AST_SAMPLE_RATE // gcd, sample_rate // gcd).astype(
                np.float32
            )

        self.load()
        windows = self._slice_windows(arr, offset_ms=offset_ms)
        if not windows:
            return AudioEventsResult()

        tags: list[AudioTagWindow] = []
        vectors: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        for win_idx, (start_ms, end_ms, win_arr) in enumerate(windows):
            spans.append((start_ms, end_ms))
            for label, conf in self._run_ast_window(win_arr):
                tags.append(
                    AudioTagWindow(
                        start_ms=start_ms,
                        end_ms=end_ms,
                        label=label,
                        category=_categorize_audioset_label(label),
                        confidence=conf,
                        window_idx=win_idx,
                    )
                )
            vectors.append(self._run_clap_window(win_arr))

        emb_matrix = (
            np.stack(vectors, axis=0).astype(np.float16)
            if vectors
            else np.empty((0, self.clap_dim), dtype=np.float16)
        )
        if emb_matrix.shape[1] != self.clap_dim:
            raise ValueError(
                f"Expected CLAP embedding dim {self.clap_dim}, got {emb_matrix.shape[1]}"
            )
        return AudioEventsResult(tags=tags, embeddings=emb_matrix, window_spans_ms=spans)

    async def tag_audio(self, audio_bytes: bytes) -> list[dict[str, Any]]:
        """AudioTagger protocol method accepting WAV bytes."""
        waveform = _wav_bytes_to_16k(audio_bytes)
        res = await asyncio.to_thread(self.analyze_waveform, waveform)
        return [
            {
                "start_ms": t.start_ms,
                "end_ms": t.end_ms,
                "label": t.label,
                "category": t.category,
                "confidence": t.confidence,
            }
            for t in res.tags
        ]

    async def encode_audio(self, audio_bytes: bytes) -> list[float]:
        """AudioEncoder protocol method accepting WAV bytes."""
        waveform = _wav_bytes_to_16k(audio_bytes)
        res = await asyncio.to_thread(self.analyze_waveform, waveform)
        if res.embeddings.shape[0] == 0:
            return [0.0] * self.clap_dim
        mean_vec = res.embeddings.astype(np.float32).mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-12:
            mean_vec = mean_vec / norm
        return mean_vec.tolist()


__all__ = [
    "AST_MODEL_ID",
    "AST_SAMPLE_RATE",
    "CLAP_EMBED_DIM",
    "CLAP_MODEL_ID",
    "CLAP_SAMPLE_RATE",
    "AudioEventsAdapter",
    "AudioEventsResult",
    "AudioTagWindow",
]
