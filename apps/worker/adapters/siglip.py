from __future__ import annotations

import asyncio
import gc
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

SIGLIP_MODEL_ID = "google/siglip-so400m-patch14-384"
SIGLIP_EMBED_DIM = 1152


def _to_pil_rgb(item: Image.Image | np.ndarray | bytes) -> Image.Image:
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(item))) as img:
            return img.convert("RGB")
    if isinstance(item, np.ndarray):
        arr = item
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise TypeError(f"Unsupported frame type for SigLIPAdapter: {type(item)!r}")


def _l2_normalize_fp16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    if f32.ndim == 1:
        f32 = f32[None, :]
    norms = np.linalg.norm(f32, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    normalized = f32 / norms
    return normalized.astype(np.float16)


class SigLIPAdapter:
    """SigLIP so400m-patch14-384 visual frame encoder returning L2-normalized 1152-d fp16 vectors."""

    def __init__(
        self,
        *,
        model_name: str = SIGLIP_MODEL_ID,
        device: str | None = None,
        precision: str = "fp16",
        batch_size: int = 16,
        embed_dim: int = SIGLIP_EMBED_DIM,
        processor: Any = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.precision = precision
        self.batch_size = max(1, batch_size)
        self.embed_dim = embed_dim
        self._processor = processor
        self._model = model
        self._resolved_device: str | None = device

    def load(self) -> None:
        """Load SigLIP model and processor onto target device if not already loaded."""
        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers import AutoImageProcessor, AutoModel

        target_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = self.precision == "fp16" and target_device.startswith("cuda")
        torch_dtype = torch.float16 if use_fp16 else torch.float32

        if self._processor is None:
            self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        if self._model is None:
            self._model = AutoModel.from_pretrained(
                self.model_name,
                dtype=torch_dtype,
            )
            self._model.to(target_device)
            self._model.eval()
        self._resolved_device = target_device

    def unload(self) -> None:
        """Release model/processor references and clear CUDA cache."""
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _extract_feature_tensor(self, model: Any, inputs: dict[str, Any]) -> Any:
        if hasattr(model, "get_image_features"):
            out = model.get_image_features(**inputs)
        elif hasattr(model, "vision_model"):
            out = model.vision_model(**inputs)
        else:
            out = model(**inputs)

        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "image_embeds") and out.image_embeds is not None:
            return out.image_embeds
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def encode_images(
        self,
        images: Sequence[Image.Image | np.ndarray | bytes],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Encode a sequence of frames into L2-normalized (N, 1152) float16 numpy array."""
        if not images:
            return np.empty((0, self.embed_dim), dtype=np.float16)

        self.load()
        assert self._processor is not None
        assert self._model is not None

        import torch

        step = max(1, batch_size or self.batch_size)
        target_device = self._resolved_device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        try:
            model_dtype = next(self._model.parameters()).dtype
        except (StopIteration, AttributeError):
            model_dtype = torch.float32

        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for idx in range(0, len(images), step):
                pil_batch = [_to_pil_rgb(item) for item in images[idx : idx + step]]
                encoded = self._processor(images=pil_batch, return_tensors="pt")
                inputs: dict[str, Any] = {}
                for key, val in encoded.items():
                    if hasattr(val, "to"):
                        if val.is_floating_point():
                            inputs[key] = val.to(device=target_device, dtype=model_dtype)
                        else:
                            inputs[key] = val.to(device=target_device)
                    else:
                        inputs[key] = val

                feats = self._extract_feature_tensor(self._model, inputs)
                if hasattr(feats, "detach"):
                    arr = feats.detach().float().cpu().numpy()
                else:
                    arr = np.asarray(feats, dtype=np.float32)
                chunks.append(_l2_normalize_fp16(arr))

        if not chunks:
            return np.empty((0, self.embed_dim), dtype=np.float16)
        result = np.concatenate(chunks, axis=0)
        if result.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected SigLIP embedding dim {self.embed_dim}, got {result.shape[1]}"
            )
        return result

    async def encode_frames(self, frames: list[bytes]) -> list[list[float]]:
        """FrameEncoder protocol method accepting image bytes."""
        vectors = await asyncio.to_thread(self.encode_images, frames)
        return vectors.astype(np.float32).tolist()


__all__ = ["SIGLIP_EMBED_DIM", "SIGLIP_MODEL_ID", "SigLIPAdapter"]
