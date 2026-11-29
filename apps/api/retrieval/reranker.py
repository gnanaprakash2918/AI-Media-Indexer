from __future__ import annotations

import asyncio
import gc
import math
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from apps.api.retrieval.fusion import FusedCandidate
from packages.core.ports import Reranker

RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANK_TOP_N = 50


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BGERerankerAdapter:
    """BAAI/bge-reranker-v2-m3 cross-encoder loaded once at API startup in fp16."""

    def __init__(
        self,
        *,
        model_name: str = RERANKER_MODEL_ID,
        device: str | None = None,
        precision: str = "fp16",
        batch_size: int = 50,
        max_length: int = 512,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.precision = precision
        self.batch_size = max(1, batch_size)
        self.max_length = max(16, max_length)
        self._tokenizer = tokenizer
        self._model = model
        self._resolved_device: str | None = device

    @property
    def is_loaded(self) -> bool:
        return self._tokenizer is not None and self._model is not None

    def load(self) -> None:
        """Load tokenizer and sequence classification cross-encoder in fp16 on CUDA."""
        if self.is_loaded:
            return

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = self.precision == "fp16" and target_device.startswith("cuda")
        torch_dtype = torch.float16 if use_fp16 else torch.float32

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._model is None:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, dtype=torch_dtype
            )
            self._model.to(target_device)
            self._model.eval()
        self._resolved_device = target_device

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        """Synchronously score `(query, doc)` pairs via cross-encoder + sigmoid."""
        if not documents:
            return []
        self.load()
        assert self._tokenizer is not None
        assert self._model is not None

        import torch

        target_device = self._resolved_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        scores: list[float] = []
        with torch.inference_mode():
            for idx in range(0, len(documents), self.batch_size):
                batch_docs = [str(d) for d in documents[idx : idx + self.batch_size]]
                pairs = [[query, doc] for doc in batch_docs]
                encoded = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {
                    k: v.to(target_device) if hasattr(v, "to") else v
                    for k, v in encoded.items()
                }
                out = self._model(**inputs)
                logits = out.logits if hasattr(out, "logits") else out
                flat = logits.view(-1).detach().float().cpu().tolist()
                scores.extend(_sigmoid(float(x)) for x in flat)
        return scores

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Reranker protocol method returning [0.0, 1.0] relevance scores."""
        return await asyncio.to_thread(self.score_pairs, query, documents)


async def rerank_candidates(
    query: str,
    candidates: Sequence[FusedCandidate],
    reranker: Reranker | None,
    *,
    event_texts: Mapping[UUID, str] | None = None,
    top_n: int = DEFAULT_RERANK_TOP_N,
    blend_alpha: float = 0.7,
) -> list[FusedCandidate]:
    """Rerank top-50 fused candidates using cross-encoder scores blended with fusion score."""
    if not candidates:
        return []
    head = list(candidates[:top_n])
    tail = list(candidates[top_n:])
    if reranker is None:
        return list(candidates)

    docs: list[str] = []
    for cand in head:
        doc = ""
        if cand.event_id is not None and event_texts is not None:
            doc = event_texts.get(cand.event_id, "")
        if not doc:
            doc = cand.snippet or " ".join(cand.tags)
        docs.append(doc)

    ce_scores = await reranker.rerank(query, docs)
    reranked_head: list[FusedCandidate] = []
    for cand, ce in zip(head, ce_scores, strict=True):
        combined = blend_alpha * float(ce) + (1.0 - blend_alpha) * float(cand.score)
        reranked_head.append(
            FusedCandidate(
                video_id=cand.video_id,
                library_id=cand.library_id,
                event_id=cand.event_id,
                start_ms=cand.start_ms,
                end_ms=cand.end_ms,
                score=round(combined, 6),
                level=cand.level,
                entity_ids=cand.entity_ids,
                tags=cand.tags,
                snippet=cand.snippet,
                modality_scores={**cand.modality_scores, "reranker": round(float(ce), 6)},
                unchecked_constraints=cand.unchecked_constraints,
            )
        )

    reranked_head.sort(key=lambda item: item.score, reverse=True)
    return [*reranked_head, *tail]


__all__ = [
    "DEFAULT_RERANK_TOP_N",
    "RERANKER_MODEL_ID",
    "BGERerankerAdapter",
    "rerank_candidates",
]
