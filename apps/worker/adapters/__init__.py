from __future__ import annotations

from apps.worker.adapters.asr import FasterWhisperASRAdapter
from apps.worker.adapters.audio_events import AudioEventsAdapter
from apps.worker.adapters.bge_m3 import (
    BGEM3Adapter,
    BGEM3EncodedBatch,
    SparseVectorData,
)
from apps.worker.adapters.diarizer import PyannoteDiarizerAdapter
from apps.worker.adapters.ocr_det import PaddleOCRDetAdapter
from apps.worker.adapters.siglip import SigLIPAdapter
from apps.worker.adapters.transnet import TransNetAdapter
from apps.worker.adapters.vllm import (
    SpeakerDescription,
    VLLMVLMAdapter,
    VLMCaptionPayload,
    VLMCaptionResult,
)

__all__ = [
    "AudioEventsAdapter",
    "BGEM3Adapter",
    "BGEM3EncodedBatch",
    "FasterWhisperASRAdapter",
    "PaddleOCRDetAdapter",
    "PyannoteDiarizerAdapter",
    "SigLIPAdapter",
    "SparseVectorData",
    "SpeakerDescription",
    "TransNetAdapter",
    "VLLMVLMAdapter",
    "VLMCaptionPayload",
    "VLMCaptionResult",
]
