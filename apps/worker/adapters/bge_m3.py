from __future__ import annotations

import asyncio
import gc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BGE_M3_MODEL_ID = "BAAI/bge-m3"
BGE_M3_EMBED_DIM = 1024


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Sparse lexical weights keyed by tokenizer vocabulary ID."""

    indices: list[int]
    values: list[float]


@dataclass(frozen=True, slots=True)
class BGEM3EncodedBatch:
    """Batched BGE-M3 output containing 1024-d dense vectors and sparse lexical weights."""

    dense: np.ndarray
    sparse: list[SparseVectorData]


def _l2_normalize_f32(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    if f32.ndim == 1:
        f32 = f32[None, :]
    norms = np.maximum(np.linalg.norm(f32, axis=-1, keepdims=True), 1e-12)
    return (f32 / norms).astype(np.float32)


def _special_token_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    all_special = getattr(tokenizer, "all_special_ids", None)
    if all_special is not None:
        ids.update(int(x) for x in all_special if x is not None)
    for attr in ("cls_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            ids.add(int(val))
    return ids


class BGEM3Adapter:
    """BAAI/bge-m3 fp16 batched encoder returning 1024-d dense + sparse lexical weights."""

    def __init__(
        self,
        *,
        model_name: str = BGE_M3_MODEL_ID,
        device: str | None = None,
        precision: str = "fp16",
        batch_size: int = 32,
        max_length: int = 512,
        embed_dim: int = BGE_M3_EMBED_DIM,
        tokenizer: Any = None,
        model: Any = None,
        sparse_linear: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.precision = precision
        self.batch_size = max(1, batch_size)
        self.max_length = max(8, max_length)
        self.embed_dim = embed_dim
        self._tokenizer = tokenizer
        self._model = model
        self._sparse_linear = sparse_linear
        self._resolved_device: str | None = device

    def _resolve_sparse_linear_path(self) -> Path | None:
        local_candidate = Path(self.model_name) / "sparse_linear.pt"
        if local_candidate.is_file():
            return local_candidate
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(self.model_name, "sparse_linear.pt")
            return Path(downloaded)
        except (OSError, RuntimeError, ValueError):
            return None

    def load(self) -> None:
        """Load BGE-M3 tokenizer, backbone, and sparse lexical linear head in fp16 on CUDA."""
        if (
            self._tokenizer is not None
            and self._model is not None
            and self._sparse_linear is not None
        ):
            return

        import torch
        from transformers import AutoModel, AutoTokenizer

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = self.precision == "fp16" and target_device.startswith("cuda")
        torch_dtype = torch.float16 if use_fp16 else torch.float32

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._model is None:
            self._model = AutoModel.from_pretrained(self.model_name, dtype=torch_dtype)
            self._model.to(target_device)
            self._model.eval()
        if self._sparse_linear is None:
            linear = torch.nn.Linear(self.embed_dim, 1)
            weights_path = self._resolve_sparse_linear_path()
            if weights_path is not None and weights_path.is_file():
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
                linear.load_state_dict(state)
            linear.to(device=target_device, dtype=torch_dtype)
            linear.eval()
            self._sparse_linear = linear

        self._resolved_device = target_device

    def unload(self) -> None:
        """Release model, tokenizer, and sparse head references and clear CUDA cache."""
        self._model = None
        self._tokenizer = None
        self._sparse_linear = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _extract_last_hidden(self, out: Any) -> Any:
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> BGEM3EncodedBatch:
        """Encode texts into L2-normalized 1024-d dense vectors and sparse lexical weights."""
        if not texts:
            return BGEM3EncodedBatch(
                dense=np.empty((0, self.embed_dim), dtype=np.float32),
                sparse=[],
            )

        self.load()
        assert self._tokenizer is not None
        assert self._model is not None

        import torch

        step = max(1, batch_size or self.batch_size)
        target_device = self._resolved_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        special_ids = _special_token_ids(self._tokenizer)

        dense_chunks: list[np.ndarray] = []
        sparse_all: list[SparseVectorData] = []

        with torch.inference_mode():
            for idx in range(0, len(texts), step):
                batch_texts = [str(t) for t in texts[idx : idx + step]]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs: dict[str, Any] = {}
                for k, v in encoded.items():
                    inputs[k] = v.to(target_device) if hasattr(v, "to") else v

                out = self._model(**inputs)
                last_hidden = self._extract_last_hidden(out)

                cls_vec = last_hidden[:, 0]
                cls_np = (
                    cls_vec.detach().float().cpu().numpy()
                    if hasattr(cls_vec, "detach")
                    else np.asarray(cls_vec, dtype=np.float32)
                )
                normed = _l2_normalize_f32(cls_np)
                if normed.shape[1] != self.embed_dim:
                    raise ValueError(
                        f"Expected BGE-M3 dense dim {self.embed_dim}, got {normed.shape[1]}"
                    )
                dense_chunks.append(normed)

                input_ids_cpu = (
                    inputs["input_ids"].detach().cpu().tolist()
                    if hasattr(inputs["input_ids"], "detach")
                    else list(inputs["input_ids"])
                )
                attn_mask = inputs.get("attention_mask")
                attn_cpu = (
                    attn_mask.detach().cpu().tolist()
                    if attn_mask is not None and hasattr(attn_mask, "detach")
                    else [[1] * len(row) for row in input_ids_cpu]
                )

                if self._sparse_linear is not None:
                    raw_scores = torch.relu(self._sparse_linear(last_hidden)).squeeze(-1)
                    if raw_scores.ndim == 1:
                        raw_scores = raw_scores.unsqueeze(0)
                    scores_cpu = raw_scores.detach().float().cpu().tolist()
                else:
                    scores_cpu = [[0.0] * len(row) for row in input_ids_cpu]

                for ids_row, mask_row, score_row in zip(
                    input_ids_cpu, attn_cpu, scores_cpu, strict=True
                ):
                    token_weights: dict[int, float] = {}
                    for tok_id, mask_val, weight in zip(
                        ids_row, mask_row, score_row, strict=True
                    ):
                        tid = int(tok_id)
                        w_val = float(weight)
                        if int(mask_val) == 0 or tid in special_ids or w_val <= 0.0:
                            continue
                        prev = token_weights.get(tid)
                        if prev is None or w_val > prev:
                            token_weights[tid] = w_val

                    sorted_ids = sorted(token_weights.keys())
                    sparse_all.append(
                        SparseVectorData(
                            indices=sorted_ids,
                            values=[token_weights[tid] for tid in sorted_ids],
                        )
                    )

        dense_mat = np.concatenate(dense_chunks, axis=0)
        return BGEM3EncodedBatch(dense=dense_mat, sparse=sparse_all)

    async def encode_hybrid(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> BGEM3EncodedBatch:
        """Async wrapper returning both 1024-d dense vectors and sparse lexical weights."""
        return await asyncio.to_thread(self.encode_batch, texts, batch_size=batch_size)

    async def encode_text(self, texts: list[str]) -> list[list[float]]:
        """TextEncoder protocol method returning 1024-d dense vectors."""
        res = await self.encode_hybrid(texts)
        return res.dense.tolist()


__all__ = [
    "BGE_M3_EMBED_DIM",
    "BGE_M3_MODEL_ID",
    "BGEM3Adapter",
    "BGEM3EncodedBatch",
    "SparseVectorData",
]
