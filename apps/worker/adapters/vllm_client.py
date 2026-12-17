from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class VLMEventAnalysis(BaseModel):
    """Single structured vLLM output replacing VLM Council, NER, Cinematography & Moderation."""

    caption: str = ""
    actions: list[str] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    shot_type: str = "medium"
    cinematography: str = ""
    moderation_flags: list[str] = Field(default_factory=list)
    uncertainty: str | None = None


class VLMClientProtocol(Protocol):
    async def analyze_event(
        self,
        *,
        frames: Sequence[Image.Image],
        transcript: str = "",
        ocr_text: str = "",
    ) -> VLMEventAnalysis: ...

    async def refine_transcript(
        self,
        *,
        raw_text: str,
        visual_context: str = "",
        ocr_text: str = "",
        language: str = "en",
    ) -> str: ...


def resolve_chat_completions_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def encode_image_data_url(image: Image.Image, *, max_side: int = 768) -> str:
    im = image.convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_json_payload(text: str) -> dict[str, Any]:
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class VLLMGemmaClient:
    """Swappable OpenAI-compatible vLLM client defaulting to Gemma 4."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8001/v1",
        model: str = "google/gemma-4-12b",
        api_key: str = "",
        timeout_s: float = 45.0,
        max_retries: int = 2,
        retry_delay_s: float = 0.25,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = resolve_chat_completions_url(base_url)
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self._client = client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _post_once(self, payload: dict[str, Any]) -> httpx.Response:
        if self._client is not None:
            return await self._client.post(
                self.url, json=payload, headers=self._headers(), timeout=self.timeout_s
            )
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            return await client.post(self.url, json=payload, headers=self._headers())

    async def _post_chat(self, payload: dict[str, Any]) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._post_once(payload)
                if resp.status_code in {502, 503, 504} and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_delay_s * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return ""
                return str((choices[0].get("message") or {}).get("content") or "")
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                is_retryable = isinstance(exc, httpx.TransportError) or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in {502, 503, 504}
                )
                if not is_retryable or attempt >= self.max_retries:
                    raise
                await asyncio.sleep(self.retry_delay_s * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def analyze_event(
        self,
        *,
        frames: Sequence[Image.Image],
        transcript: str = "",
        ocr_text: str = "",
    ) -> VLMEventAnalysis:
        """Analyze 1-4 keyframes + local speech/OCR in a single structured Gemma 4 call."""
        system_prompt = (
            "You are a precise video event analyst. Return ONLY valid JSON matching: "
            '{"caption": str, "actions": [str], "objects": [str], "entities": [str], '
            '"shot_type": str, "cinematography": str, '
            '"moderation_flags": [str], "uncertainty": str|null}. '
            "Be concise, factual, and never invent unseen objects or speakers."
        )
        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Transcript: {transcript or '(none)'}\n"
                    f"On-screen OCR: {ocr_text or '(none)'}\n"
                    "Describe what happens across these keyframes:"
                ),
            }
        ]
        for frame in frames[:4]:
            content_parts.append(
                {"type": "image_url", "image_url": {"url": encode_image_data_url(frame)}}
            )

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_parts},
            ],
        }
        raw = await self._post_chat(payload)
        try:
            parsed = _parse_json_payload(raw)
            return VLMEventAnalysis.model_validate(parsed)
        except Exception as exc:
            logger.warning("VLM JSON parse fallback (%s): %s", exc, raw[:120])
            return VLMEventAnalysis(caption=raw.strip()[:500], uncertainty="unstructured_fallback")

    async def refine_transcript(
        self,
        *,
        raw_text: str,
        visual_context: str = "",
        ocr_text: str = "",
        language: str = "en",
    ) -> str:
        """Contextual ROVER-style ASR cleanup aligned with visual/OCR cues."""
        if not raw_text.strip():
            return raw_text
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Fix obvious phonetic/proper-noun ASR typos using visual and OCR context. "
                        f"Preserve original language ({language}) and meaning. "
                        "Return ONLY corrected text."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Raw ASR: {raw_text}\n"
                        f"Visual context: {visual_context or '(none)'}\n"
                        f"OCR text: {ocr_text or '(none)'}"
                    ),
                },
            ],
        }
        cleaned = (await self._post_chat(payload)).strip()
        return cleaned or raw_text
