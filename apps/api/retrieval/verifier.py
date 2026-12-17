from __future__ import annotations

import io
import logging
from typing import Protocol

import httpx
from PIL import Image

from apps.worker.adapters.vllm_client import (
    _parse_json_payload,
    encode_image_data_url,
    resolve_chat_completions_url,
)
from packages.core.domain import SearchHit
from packages.core.storage import ObjectStore

logger = logging.getLogger(__name__)


class HitVerifierProtocol(Protocol):
    async def verify_hits(
        self,
        query: str,
        hits: list[SearchHit],
        object_store: ObjectStore,
        *,
        top_k: int = 5,
    ) -> list[SearchHit]: ...


class VLMHitVerifier:
    """Verify top-k visual candidates with Gemma 4 via vLLM and filter false positives."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8001/v1",
        model: str = "google/gemma-4-12b",
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = resolve_chat_completions_url(base_url)
        self.model = model
        self.api_key = api_key
        self._client = client

    async def _verify_one(self, query: str, frame: Image.Image, snippet: str) -> tuple[bool, float]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 96,
            "messages": [
                {
                    "role": "system",
                    "content": 'Check if the image/snippet matches the query. Return JSON: {"match": bool, "confidence": float}.',
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Query: {query}\nSnippet: {snippet or '(none)'}"},
                        {"type": "image_url", "image_url": {"url": encode_image_data_url(frame)}},
                    ],
                },
            ],
        }
        try:
            if self._client is not None:
                r = await self._client.post(self.url, json=payload, headers=headers, timeout=15.0)
                r.raise_for_status()
                raw = str((r.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
            else:
                async with httpx.AsyncClient(timeout=15.0) as http:
                    r = await http.post(self.url, json=payload, headers=headers)
                    r.raise_for_status()
                    raw = str((r.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
            parsed = _parse_json_payload(raw)
            return bool(parsed.get("match", True)), float(parsed.get("confidence", 0.5))
        except Exception as exc:
            logger.debug("VLM verify fallback: %s", exc)
            return True, 0.5

    async def verify_hits(
        self,
        query: str,
        hits: list[SearchHit],
        object_store: ObjectStore,
        *,
        top_k: int = 5,
    ) -> list[SearchHit]:
        if not hits or top_k <= 0:
            return hits
        verified: list[SearchHit] = []
        for idx, hit in enumerate(hits):
            if idx >= top_k or hit.event_id is None:
                verified.append(hit)
                continue
            kf_key = f"videos/{hit.video_id}/keyframes/{hit.event_id}.webp"
            if not await object_store.exists(kf_key):
                verified.append(hit)
                continue
            raw_bytes = await object_store.get_bytes(kf_key)
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            ok, conf = await self._verify_one(query, img, hit.snippet)
            if ok:
                verified.append(
                    hit.model_copy(
                        update={
                            "score": round(hit.score + 0.1 * conf, 6),
                            "matched_modalities": sorted(set(hit.matched_modalities) | {"vlm_verified"}),
                        }
                    )
                )
        return sorted(verified, key=lambda h: h.score, reverse=True)
