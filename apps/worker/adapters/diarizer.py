from __future__ import annotations

import asyncio
import gc
import os
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DIARIZER_MODEL_ID = "pyannote/speaker-diarization-3.1"
SPEAKER_EMBED_DIM = 256
DIARIZER_SAMPLE_RATE = 16000


@dataclass(frozen=True, slots=True)
class SpeakerTurnSegment:
    start_ms: int
    end_ms: int
    speaker_label: str
    confidence: float | None = None


@dataclass(slots=True)
class DiarizationResult:
    turns: list[SpeakerTurnSegment] = field(default_factory=list)
    centroids: dict[str, np.ndarray] = field(default_factory=dict)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


class PyannoteDiarizerAdapter:
    """pyannote/speaker-diarization-3.1 adapter returning turns + 256-d WeSpeaker centroids."""

    def __init__(
        self,
        *,
        model_name: str = DIARIZER_MODEL_ID,
        device: str | None = None,
        hf_token: str | None = None,
        embedding_dim: int = SPEAKER_EMBED_DIM,
        pipeline: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.hf_token = hf_token
        self.embedding_dim = embedding_dim
        self._pipeline = pipeline

    def load(self) -> None:
        """Load the pyannote speaker-diarization-3.1 pipeline."""
        if self._pipeline is not None:
            return

        import inspect

        import torch
        from pyannote.audio import Pipeline

        token = (
            self.hf_token
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        )
        sig = inspect.signature(Pipeline.from_pretrained)
        kwargs: dict[str, Any] = {}
        if token:
            if "token" in sig.parameters:
                kwargs["token"] = token
            elif "use_auth_token" in sig.parameters:
                kwargs["use_auth_token"] = token

        pipeline = Pipeline.from_pretrained(self.model_name, **kwargs)
        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if pipeline is not None and hasattr(pipeline, "to"):
            pipeline.to(torch.device(target_device))
        self._pipeline = pipeline

    def unload(self) -> None:
        """Release pipeline references and clear CUDA cache."""
        self._pipeline = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _unpack_pipeline_output(self, raw: Any) -> tuple[Any, np.ndarray | None]:
        # pyannote 3.x returns (Annotation, embeddings) when return_embeddings=True
        if isinstance(raw, tuple) and len(raw) == 2:
            return raw[0], raw[1]
        # pyannote 4.x may return DiarizeOutput dataclass
        if hasattr(raw, "speaker_diarization"):
            emb = getattr(raw, "speaker_embeddings", None)
            return raw.speaker_diarization, emb
        return raw, getattr(raw, "speaker_embeddings", None)

    def diarize_audio(
        self,
        audio: str | Path | np.ndarray,
        *,
        sample_rate: int = DIARIZER_SAMPLE_RATE,
        offset_ms: int = 0,
    ) -> DiarizationResult:
        """Run speaker diarization and return turns + L2-normalized 256-d centroids."""
        self.load()
        assert self._pipeline is not None

        if isinstance(audio, np.ndarray):
            if audio.size == 0:
                return DiarizationResult()
            import torch

            tensor = torch.from_numpy(
                np.ascontiguousarray(audio, dtype=np.float32)
            ).unsqueeze(0)
            pipeline_input: Any = {"waveform": tensor, "sample_rate": sample_rate}
        else:
            audio_path = Path(audio)
            if audio_path.suffix.lower() == ".wav":
                import torch

                with wave.open(str(audio_path), "rb") as wf:
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    sr = wf.getframerate()
                    raw_frames = wf.readframes(wf.getnframes())
                if sw == 2 and raw_frames:
                    pcm = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
                    pcm = pcm.reshape(-1, ch).T if ch > 1 else pcm[None, :]
                    pipeline_input = {
                        "waveform": torch.from_numpy(np.ascontiguousarray(pcm)),
                        "sample_rate": sr,
                    }
                else:
                    return DiarizationResult()
            else:
                pipeline_input = str(audio_path)

        try:
            raw = self._pipeline(pipeline_input, return_embeddings=True)
        except TypeError:
            raw = self._pipeline(pipeline_input)

        annotation, embeddings = self._unpack_pipeline_output(raw)
        if annotation is None:
            return DiarizationResult()

        turns: list[SpeakerTurnSegment] = []
        for segment, _track, label in annotation.itertracks(yield_label=True):
            start_ms = offset_ms + max(0, round(float(segment.start) * 1000))
            end_ms = offset_ms + max(
                round(float(segment.start) * 1000),
                round(float(segment.end) * 1000),
            )
            if end_ms <= start_ms:
                continue
            turns.append(
                SpeakerTurnSegment(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    speaker_label=str(label),
                    confidence=None,
                )
            )

        centroids: dict[str, np.ndarray] = {}
        labels = list(annotation.labels()) if hasattr(annotation, "labels") else []
        if embeddings is not None and len(labels) > 0:
            emb_arr = np.asarray(
                embeddings.detach().cpu().numpy()
                if hasattr(embeddings, "detach")
                else embeddings,
                dtype=np.float32,
            )
            for idx, label in enumerate(labels):
                if idx < len(emb_arr):
                    vec = _l2_normalize(emb_arr[idx])
                    if vec.size == self.embedding_dim:
                        centroids[str(label)] = vec

        return DiarizationResult(turns=turns, centroids=centroids)

    async def diarize(self, audio_path: str) -> list[dict[str, Any]]:
        """Diarizer protocol method."""
        result = await asyncio.to_thread(self.diarize_audio, audio_path)
        rows: list[dict[str, Any]] = []
        for turn in result.turns:
            centroid = result.centroids.get(turn.speaker_label)
            rows.append(
                {
                    "start_ms": turn.start_ms,
                    "end_ms": turn.end_ms,
                    "speaker_label": turn.speaker_label,
                    "confidence": turn.confidence,
                    "centroid": centroid.tolist() if centroid is not None else None,
                }
            )
        return rows


__all__ = [
    "DIARIZER_MODEL_ID",
    "DIARIZER_SAMPLE_RATE",
    "SPEAKER_EMBED_DIM",
    "DiarizationResult",
    "PyannoteDiarizerAdapter",
    "SpeakerTurnSegment",
]
