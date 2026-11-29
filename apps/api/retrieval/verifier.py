from __future__ import annotations

import asyncio
import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, Field

from apps.api.retrieval.fusion import FusedCandidate
from apps.worker.adapters.vllm import (
    DEFAULT_VLLM_ENDPOINT,
    DEFAULT_VLLM_MODEL,
    _encode_frame_data_url,
    _resolve_chat_completions_url,
    _strip_markdown_fences,
)
from packages.core.config import Settings

VerdictType = Literal["verified", "uncertain", "not_found"]

DEFAULT_VERIFIER_CACHE_SIZE = 2048
DEFAULT_VERIFY_TOP_K = 5
DEFAULT_VERIFIER_TIMEOUT_S = 10.0

VERIFY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["verified", "uncertain", "not_found"]},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
        "refined_start_ms": {"type": ["integer", "null"]},
        "refined_end_ms": {"type": ["integer", "null"]},
    },
    "required": [
        "verdict",
        "confidence",
        "reason",
        "refined_start_ms",
        "refined_end_ms",
    ],
    "additionalProperties": False,
}

VERIFY_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "constraint_verification",
        "strict": True,
        "schema": VERIFY_JSON_SCHEMA,
    },
}


class VerifierLLMOutput(BaseModel):
    """Structured VLM verification output per candidate event."""

    verdict: VerdictType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    refined_start_ms: int | None = None
    refined_end_ms: int | None = None


@dataclass(frozen=True, slots=True)
class VerifiedHit:
    """Candidate hit enriched with VLM constraint verification badge and refined bounds."""

    candidate: FusedCandidate
    verdict: VerdictType
    confidence: float
    reason: str
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of Stage 3 SSE VLM verification, supporting explicit not_found refusal."""

    status: Literal["verified", "partial", "not_found"]
    refusal_reason: str | None = None
    hits: list[VerifiedHit] = field(default_factory=list)


def hash_query(query: str) -> str:
    """Compute canonical SHA-256 query hash for `(query_hash, event_id)` caching."""
    normalized = " ".join(query.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class VLMVerifier:
    """Cached VLM constraint verifier keyed by `(query_hash, event_id)`."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_VLLM_ENDPOINT,
        model_name: str = DEFAULT_VLLM_MODEL,
        cache_size: int = DEFAULT_VERIFIER_CACHE_SIZE,
        timeout_s: float = DEFAULT_VERIFIER_TIMEOUT_S,
        max_concurrency: int = 8,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.completions_url = _resolve_chat_completions_url(endpoint)
        self.model_name = model_name
        self.cache_size = max(1, cache_size)
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._cache: OrderedDict[tuple[str, str], VerifierLLMOutput] = OrderedDict()

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> VLMVerifier:
        cfg = settings or Settings()
        vlm_cfg = (cfg.profile_data or {}).get("models", {}).get("vlm", {}) or {}
        return cls(
            endpoint=str(vlm_cfg.get("endpoint") or DEFAULT_VLLM_ENDPOINT),
            model_name=str(vlm_cfg.get("model") or DEFAULT_VLLM_MODEL),
            client=client,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=3.0)
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    def get_cached(self, query_hash: str, event_key: str) -> VerifierLLMOutput | None:
        key = (query_hash, event_key)
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
        return hit

    def put_cached(
        self, query_hash: str, event_key: str, val: VerifierLLMOutput
    ) -> None:
        key = (query_hash, event_key)
        self._cache[key] = val
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def _verify_single(
        self,
        query: str,
        q_hash: str,
        cand: FusedCandidate,
        *,
        event_text: str,
        frames: Sequence[bytes],
    ) -> VerifiedHit:
        ev_key = str(cand.event_id) if cand.event_id is not None else f"{cand.video_id}:{cand.start_ms}:{cand.end_ms}"
        cached = self.get_cached(q_hash, ev_key)
        if cached is not None:
            refined = _apply_refined_bounds(cand, cached)
            return VerifiedHit(
                candidate=refined,
                verdict=cached.verdict,
                confidence=cached.confidence,
                reason=cached.reason,
                cache_hit=True,
            )

        user_content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _encode_frame_data_url(f)}}
            for f in frames[:4]
        ]
        user_content.append(
            {
                "type": "text",
                "text": (
                    f"Query: {query}\n"
                    f"Candidate span: {cand.start_ms}ms - {cand.end_ms}ms\n"
                    f"Evidence text: {event_text or cand.snippet or '(none)'}\n"
                    "Verify if this event satisfies the query. Return 'not_found' if "
                    "contradicted or absent; 'verified' if clearly satisfied; 'uncertain' otherwise."
                ),
            }
        )
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict video search verifier. Refuse false positives with "
                        "verdict='not_found' when visual/text evidence does not match."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "max_tokens": 192,
            "response_format": VERIFY_RESPONSE_FORMAT,
        }

        try:
            client = self._get_client()
            async with self._semaphore:
                resp = await client.post(self.completions_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            raw_txt = _strip_markdown_fences(str(data["choices"][0]["message"]["content"]))
            parsed = VerifierLLMOutput.model_validate(json.loads(raw_txt))
            self.put_cached(q_hash, ev_key, parsed)
            return VerifiedHit(
                candidate=_apply_refined_bounds(cand, parsed),
                verdict=parsed.verdict,
                confidence=parsed.confidence,
                reason=parsed.reason,
                cache_hit=False,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return VerifiedHit(
                candidate=cand,
                verdict="uncertain",
                confidence=cand.score,
                reason="verifier unavailable",
                cache_hit=False,
            )

    async def verify_candidates(
        self,
        query: str,
        candidates: Sequence[FusedCandidate],
        *,
        event_texts: Mapping[UUID, str] | None = None,
        event_keyframes: Mapping[UUID, list[str]] | None = None,
        object_store: Any = None,
        top_k: int = DEFAULT_VERIFY_TOP_K,
    ) -> VerificationResult:
        """Verify top-K candidates with VLM, caching by `(query_hash, event_id)`."""
        if not candidates:
            return VerificationResult(
                status="not_found",
                refusal_reason="No matching candidates found for query constraints.",
                hits=[],
            )

        q_hash = hash_query(query)
        target_cands = list(candidates[:top_k])

        async def _verify_with_frames(cand: FusedCandidate) -> VerifiedHit:
            frames: list[bytes] = []
            if object_store is not None and cand.event_id is not None and event_keyframes:
                keys = event_keyframes.get(cand.event_id, [])[:4]
                if keys:
                    loaded = await asyncio.gather(
                        *(object_store.get_object(k) for k in keys),
                        return_exceptions=True,
                    )
                    frames = [item for item in loaded if isinstance(item, bytes)]
            ev_txt = (
                (event_texts or {}).get(cand.event_id, "")
                if cand.event_id is not None
                else cand.snippet
            )
            return await self._verify_single(
                query, q_hash, cand, event_text=ev_txt, frames=frames
            )

        verified_hits = list(
            await asyncio.gather(*(_verify_with_frames(c) for c in target_cands))
        )

        # Keep non-rejected hits first; if all verified hits are explicitly not_found -> refuse!
        accepted = [h for h in verified_hits if h.verdict != "not_found"]
        if not accepted:
            return VerificationResult(
                status="not_found",
                refusal_reason="VLM verification rejected all candidate events as not_found.",
                hits=verified_hits,
            )

        has_verified = any(h.verdict == "verified" for h in accepted)
        return VerificationResult(
            status="verified" if has_verified else "partial",
            refusal_reason=None,
            hits=verified_hits,
        )


def _apply_refined_bounds(
    cand: FusedCandidate, out: VerifierLLMOutput
) -> FusedCandidate:
    new_s = cand.start_ms
    new_e = cand.end_ms
    if (
        out.refined_start_ms is not None
        and out.refined_end_ms is not None
        and 0 <= out.refined_start_ms < out.refined_end_ms
    ):
        new_s = int(out.refined_start_ms)
        new_e = int(out.refined_end_ms)
    return FusedCandidate(
        video_id=cand.video_id,
        library_id=cand.library_id,
        event_id=cand.event_id,
        start_ms=new_s,
        end_ms=new_e,
        score=cand.score,
        level=cand.level,
        entity_ids=cand.entity_ids,
        tags=cand.tags,
        snippet=cand.snippet,
        modality_scores=cand.modality_scores,
        unchecked_constraints=cand.unchecked_constraints,
    )


__all__ = [
    "DEFAULT_VERIFIER_CACHE_SIZE",
    "DEFAULT_VERIFIER_TIMEOUT_S",
    "DEFAULT_VERIFY_TOP_K",
    "VERIFY_JSON_SCHEMA",
    "VERIFY_RESPONSE_FORMAT",
    "VLMVerifier",
    "VerdictType",
    "VerificationResult",
    "VerifiedHit",
    "VerifierLLMOutput",
    "hash_query",
]
