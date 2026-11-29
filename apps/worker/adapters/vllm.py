from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import httpx
from pydantic import BaseModel, Field, field_validator

from packages.core.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_VLLM_ENDPOINT = "http://localhost:8001/v1"
DEFAULT_VLLM_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_VLM_MAX_CONCURRENCY = 16
MIN_VLM_CONCURRENCY = 8
MAX_VLM_CONCURRENCY = 32

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise multimodal video event annotator. "
    "Analyze the chronological keyframes, diarized speaker turns, and transcript. "
    "Return ONLY valid JSON matching the requested schema. "
    "Every active speaker ID provided in the prompt must be explicitly bound in "
    "speaker_descriptions to their visible appearance/traits and actions."
)

DEFAULT_CAPTION_PROMPT = (
    "Describe the visual scene, entities, actions, and any visible speakers."
)

EVENT_CAPTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "visual_caption": {"type": "string"},
        "speaker_descriptions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker_id": {"type": "string"},
                    "visual_traits": {"type": "string"},
                    "actions": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": [
                    "speaker_id",
                    "visual_traits",
                    "actions",
                    "description",
                ],
                "additionalProperties": False,
            },
        },
        "entities": {
            "type": "array",
            "items": {"type": "string"},
        },
        "actions": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "visual_caption",
        "speaker_descriptions",
        "entities",
        "actions",
    ],
    "additionalProperties": False,
}

EVENT_CAPTION_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "event_vlm_caption",
        "strict": True,
        "schema": EVENT_CAPTION_JSON_SCHEMA,
    },
}

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class SpeakerDescription(BaseModel):
    """Speaker-aware visual grounding entry binding a speaker ID to traits and actions."""

    speaker_id: str
    visual_traits: str = ""
    actions: str = ""
    description: str = ""


class VLMCaptionPayload(BaseModel):
    """Structured JSON output produced by the VLM for an active event."""

    visual_caption: str = ""
    speaker_descriptions: list[SpeakerDescription] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)

    @field_validator("speaker_descriptions", mode="before")
    @classmethod
    def _coerce_speaker_descriptions(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, dict):
            out: list[dict[str, Any]] = []
            for spk_id, desc in value.items():
                if isinstance(desc, dict):
                    out.append({"speaker_id": str(spk_id), **desc})
                else:
                    text = str(desc).strip()
                    out.append(
                        {
                            "speaker_id": str(spk_id),
                            "visual_traits": text,
                            "actions": "",
                            "description": text,
                        }
                    )
            return out
        return list(value)

    @field_validator("entities", "actions", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            item = value.strip()
            return [item] if item else []
        return [str(v).strip() for v in value if str(v).strip()]


@dataclass(frozen=True, slots=True)
class VLMCaptionResult:
    """Parsed VLM caption payload together with token accounting metadata."""

    payload: VLMCaptionPayload
    raw_json: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


def _detect_image_mime(frame: bytes) -> str:
    if len(frame) >= 12 and frame[:4] == b"RIFF" and frame[8:12] == b"WEBP":
        return "image/webp"
    if frame.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if frame.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "image/webp"


def _encode_frame_data_url(frame: bytes) -> str:
    mime = _detect_image_mime(frame)
    b64 = base64.b64encode(frame).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _strip_markdown_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _resolve_chat_completions_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _resolve_models_url(endpoint: str) -> str:
    comp = _resolve_chat_completions_url(endpoint)
    return comp.removesuffix("/chat/completions") + "/models"


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


class VLLMVLMAdapter:
    """Async OpenAI-compatible vLLM adapter enforcing structured JSON event captions."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_VLLM_ENDPOINT,
        model_name: str = DEFAULT_VLLM_MODEL,
        max_concurrency: int = DEFAULT_VLM_MAX_CONCURRENCY,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.2,
        max_tokens: int = 512,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        self.endpoint = endpoint
        self.completions_url = _resolve_chat_completions_url(endpoint)
        self.models_url = _resolve_models_url(endpoint)
        self.model_name = model_name
        self.max_concurrency = max_concurrency
        self.api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(0, max_retries)
        self._client = client
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(max_concurrency)

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        max_concurrency: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> VLLMVLMAdapter:
        """Construct adapter from Settings/YAML profile (`models.vlm`) and env overrides."""
        cfg = settings or Settings()
        vlm_cfg = (cfg.profile_data or {}).get("models", {}).get("vlm", {}) or {}
        endpoint = str(
            os.environ.get("VLLM_ENDPOINT")
            or vlm_cfg.get("endpoint")
            or DEFAULT_VLLM_ENDPOINT
        )
        model_name = str(
            os.environ.get("VLLM_MODEL")
            or vlm_cfg.get("model")
            or DEFAULT_VLLM_MODEL
        )
        raw_conc = (
            max_concurrency
            if max_concurrency is not None
            else os.environ.get("VLM_MAX_CONCURRENCY")
            or vlm_cfg.get("max_concurrency")
            or DEFAULT_VLM_MAX_CONCURRENCY
        )
        conc = max(MIN_VLM_CONCURRENCY, min(MAX_VLM_CONCURRENCY, int(raw_conc)))
        return cls(
            endpoint=endpoint,
            model_name=model_name,
            max_concurrency=conc,
            client=client,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            limits = httpx.Limits(
                max_connections=max(32, self.max_concurrency + 8),
                max_keepalive_connections=self.max_concurrency,
            )
            timeout = httpx.Timeout(self.timeout_s, connect=10.0)
            self._client = httpx.AsyncClient(limits=limits, timeout=timeout)
            self._owns_client = True
        return self._client

    async def __aenter__(self) -> Self:
        self._get_client()
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient if owned by this adapter."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    def unload(self) -> None:
        """Best-effort synchronous cleanup hook for StageMajorScheduler."""
        if self._client is None or not self._owns_client:
            return
        client = self._client
        self._client = None
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(client.aclose())
        except RuntimeError:
            pass

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def build_request_payload(
        self,
        frames: Sequence[bytes],
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Build OpenAI Chat Completions payload with image_url parts and json_schema."""
        user_content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": _encode_frame_data_url(frame)},
            }
            for frame in frames
        ]
        user_content.append({"type": "text", "text": prompt})

        return {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt or DEFAULT_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": EVENT_CAPTION_RESPONSE_FORMAT,
        }

    async def _post_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self._semaphore:
                    resp = await client.post(
                        self.completions_url,
                        json=payload,
                        headers=self._headers(),
                    )
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return dict(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))
        assert last_exc is not None
        raise last_exc

    async def caption_structured(
        self,
        frames: Sequence[bytes],
        prompt: str,
        *,
        system_prompt: str | None = None,
    ) -> VLMCaptionResult:
        """Caption 1-4 frames + prompt via vLLM and validate structured JSON output."""
        req_payload = self.build_request_payload(
            frames, prompt, system_prompt=system_prompt
        )
        data = await self._post_completion(req_payload)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"vLLM response missing choices: {data!r}")

        msg = choices[0].get("message") or {}
        raw_text = _strip_markdown_fences(_extract_message_text(msg.get("content")))
        parsed_obj = json.loads(raw_text)
        caption_payload = VLMCaptionPayload.model_validate(parsed_obj)

        usage = data.get("usage") or {}
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")

        return VLMCaptionResult(
            payload=caption_payload,
            raw_json=json.dumps(caption_payload.model_dump(), ensure_ascii=False),
            model=str(data.get("model") or self.model_name),
            input_tokens=int(in_tok) if in_tok is not None else None,
            output_tokens=int(out_tok) if out_tok is not None else None,
        )

    async def caption(self, frames: list[bytes], prompt: str | None = None) -> str:
        """Captioner protocol method returning serialized structured JSON."""
        result = await self.caption_structured(
            frames, prompt or DEFAULT_CAPTION_PROMPT
        )
        return result.raw_json

    async def caption_batch(
        self,
        requests: Sequence[tuple[Sequence[bytes], str]],
        *,
        system_prompt: str | None = None,
    ) -> list[VLMCaptionResult]:
        """Run a batch of structured caption requests bounded by asyncio.Semaphore."""
        if not requests:
            return []
        tasks = [
            self.caption_structured(frames, prompt, system_prompt=system_prompt)
            for frames, prompt in requests
        ]
        return list(await asyncio.gather(*tasks))

    async def list_models(self) -> list[str]:
        """Query /v1/models on the vLLM endpoint."""
        client = self._get_client()
        resp = await client.get(self.models_url, headers=self._headers())
        resp.raise_for_status()
        data = resp.json()
        return [str(m["id"]) for m in data.get("data") or [] if "id" in m]

    async def health_check(self) -> bool:
        """Return True if the vLLM server responds with at least one model."""
        try:
            models = await self.list_models()
            return len(models) > 0
        except (httpx.HTTPError, ValueError):
            return False


__all__ = [
    "DEFAULT_CAPTION_PROMPT",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_VLLM_ENDPOINT",
    "DEFAULT_VLLM_MODEL",
    "DEFAULT_VLM_MAX_CONCURRENCY",
    "EVENT_CAPTION_JSON_SCHEMA",
    "EVENT_CAPTION_RESPONSE_FORMAT",
    "MAX_VLM_CONCURRENCY",
    "MIN_VLM_CONCURRENCY",
    "SpeakerDescription",
    "VLLMVLMAdapter",
    "VLMCaptionPayload",
    "VLMCaptionResult",
]
