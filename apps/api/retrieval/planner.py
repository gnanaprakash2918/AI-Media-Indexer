from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, Field

from packages.core.config import Settings
from packages.core.domain import QueryPlan

logger = logging.getLogger(__name__)

DEFAULT_PLANNER_ENDPOINT = "http://localhost:8001/v1"
DEFAULT_PLANNER_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_PLANNER_TIMEOUT_S = 2.0
DEFAULT_PLANNER_CACHE_SIZE = 1024

_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")

PLANNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "visual": {"type": "string"},
        "visual_en": {"type": "string"},
        "speech": {"type": "string"},
        "ocr": {"type": "string"},
        "audio": {"type": "string"},
        "entities": {"type": "array", "items": {"type": "string"}},
        "anchor": {"type": "string"},
        "relation": {"type": "string"},
        "level": {"type": "string"},
    },
    "required": [
        "visual",
        "visual_en",
        "speech",
        "ocr",
        "audio",
        "entities",
        "anchor",
        "relation",
        "level",
    ],
    "additionalProperties": False,
}

PLANNER_RESPONSE_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "retrieval_query_plan",
        "strict": True,
        "schema": PLANNER_JSON_SCHEMA,
    },
}

_PLANNER_SYSTEM_PROMPT = (
    "You convert a user's multimodal video search query into a structured JSON QueryPlan. "
    "Fields: visual (visual scene/object/action description), visual_en (concise English "
    "translation of the visual query for English-only SigLIP; if the query is non-English such as "
    "Tamil, translate visual concepts to English in visual_en while preserving original script in "
    "speech), speech (spoken words/dialogue in original language), ocr (on-screen text), "
    "audio (music/SFX/ambient sound), entities (people/objects), anchor (reference event), "
    "relation (before|after|during|near or empty), level (event|scene|chapter)."
)


class LLMQueryPlanPayload(BaseModel):
    """Structured JSON schema returned by the query planner LLM."""

    visual: str = ""
    visual_en: str = ""
    speech: str = ""
    ocr: str = ""
    audio: str = ""
    entities: list[str] = Field(default_factory=list)
    anchor: str = ""
    relation: str = ""
    level: str = "event"


@dataclass(frozen=True, slots=True)
class PlannerResult:
    """QueryPlan plus planner execution telemetry."""

    plan: QueryPlan
    cache_hit: bool
    timed_out: bool
    used_fallback: bool
    siglip_query_en: str
    bge_query_multilingual: str


def is_non_english_query(query: str) -> bool:
    """Return True when the query contains non-ASCII script (e.g., Tamil)."""
    return bool(_NON_ASCII_RE.search(query))


def _resolve_chat_url(endpoint: str) -> str:
    base = endpoint.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _heuristic_fallback_plan(
    query: str,
    *,
    matched_entities: tuple[str, ...] = (),
) -> QueryPlan:
    q = query.strip()
    q_lower = q.lower()

    relation = ""
    anchor = ""
    for rel_word in ("before", "after", "during"):
        m = re.search(rf"\b{rel_word}\b\s+(.+)$", q, flags=re.IGNORECASE)
        if m:
            relation = rel_word
            anchor = m.group(1).strip()
            break

    level = "event"
    if re.search(r"\bchapters?\b", q_lower):
        level = "chapter"
    elif re.search(r"\bscenes?\b", q_lower):
        level = "scene"

    audio_cue = ""
    for cue in ("music", "applause", "laughter", "siren", "alarm", "bark", "crying", "cheering"):
        if cue in q_lower:
            audio_cue = cue
            break

    ocr_cue = ""
    if any(k in q_lower for k in ("slide", "screen", "title", "sign", "text", "subtitle")):
        ocr_cue = q

    non_en = is_non_english_query(q)
    # Keep original text for multilingual BGE-M3; visual_en stays empty for non-English if untranslated
    visual_en = "" if non_en else q
    speech = q

    modalities: list[str] = ["vision", "text"]
    if audio_cue:
        modalities.append("audio")

    return QueryPlan(
        raw_query=q,
        sub_queries=tuple(p for p in (visual_en, speech, ocr_cue, audio_cue) if p),
        filters={"non_english": non_en, "has_tamil": bool(_TAMIL_RE.search(q))},
        modalities=tuple(modalities),
        visual=q,
        visual_en=visual_en,
        speech=speech,
        ocr=ocr_cue,
        audio=audio_cue,
        entities=matched_entities,
        anchor=anchor,
        relation=relation,
        level=level,
    )


class QueryPlanner:
    """Cached typed query planner with 2 s LLM timeout and non-English visual translation."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        model_name: str | None = None,
        timeout_s: float = DEFAULT_PLANNER_TIMEOUT_S,
        cache_size: int = DEFAULT_PLANNER_CACHE_SIZE,
        enabled: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.endpoint = endpoint or os.environ.get("PLANNER_ENDPOINT") or DEFAULT_PLANNER_ENDPOINT
        self.completions_url = _resolve_chat_url(self.endpoint)
        self.model_name = model_name or os.environ.get("PLANNER_MODEL") or DEFAULT_PLANNER_MODEL
        self.timeout_s = max(0.05, float(timeout_s))
        self.cache_size = max(1, int(cache_size))
        self.enabled = enabled
        self._client = client
        self._owns_client = client is None
        self._cache: OrderedDict[tuple[str, str], QueryPlan] = OrderedDict()

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        enabled: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> QueryPlanner:
        cfg = settings or Settings()
        models_cfg = (cfg.profile_data or {}).get("models", {}) or {}
        planner_cfg = models_cfg.get("planner") or models_cfg.get("vlm") or {}
        return cls(
            endpoint=str(planner_cfg.get("endpoint") or DEFAULT_PLANNER_ENDPOINT),
            model_name=str(planner_cfg.get("model") or DEFAULT_PLANNER_MODEL),
            enabled=enabled,
            client=client,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_s, connect=min(1.0, self.timeout_s))
            )
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    def _cache_get(self, key: tuple[str, str]) -> QueryPlan | None:
        plan = self._cache.get(key)
        if plan is not None:
            self._cache.move_to_end(key)
        return plan

    def _cache_put(self, key: tuple[str, str], plan: QueryPlan) -> None:
        self._cache[key] = plan
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _build_llm_payload(self, query: str) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Query: {query}"},
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": PLANNER_RESPONSE_FORMAT,
        }

    async def _call_llm(self, query: str) -> LLMQueryPlanPayload:
        client = self._get_client()
        resp = await client.post(self.completions_url, json=self._build_llm_payload(query))
        resp.raise_for_status()
        data = resp.json()
        raw_content = str(data["choices"][0]["message"]["content"]).strip()
        return LLMQueryPlanPayload.model_validate(json.loads(raw_content))

    async def plan(
        self,
        query: str,
        *,
        scope_key: str = "global",
        matched_entities: tuple[str, ...] = (),
        use_cache: bool = True,
    ) -> PlannerResult:
        """Produce a typed QueryPlan within 2 s, translating non-English visual cues for SigLIP."""
        normalized = " ".join(query.strip().split())
        cache_key = (scope_key, normalized.lower())

        if use_cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return PlannerResult(
                    plan=cached,
                    cache_hit=True,
                    timed_out=False,
                    used_fallback=False,
                    siglip_query_en=cached.visual_en or cached.visual,
                    bge_query_multilingual=cached.raw_query,
                )

        if not self.enabled:
            fb = _heuristic_fallback_plan(normalized, matched_entities=matched_entities)
            if use_cache:
                self._cache_put(cache_key, fb)
            return PlannerResult(
                plan=fb,
                cache_hit=False,
                timed_out=False,
                used_fallback=True,
                siglip_query_en=fb.visual_en,
                bge_query_multilingual=fb.raw_query,
            )

        timed_out = False
        used_fallback = False
        try:
            llm_out = await asyncio.wait_for(
                self._call_llm(normalized), timeout=self.timeout_s
            )
            merged_entities = tuple(
                dict.fromkeys([*matched_entities, *(e.strip() for e in llm_out.entities if e.strip())])
            )
            non_en = is_non_english_query(normalized)
            visual_en = llm_out.visual_en.strip() or (
                "" if non_en else (llm_out.visual.strip() or normalized)
            )
            speech = llm_out.speech.strip() or normalized
            modalities: list[str] = []
            if visual_en or llm_out.visual.strip():
                modalities.append("vision")
            if speech or llm_out.ocr.strip():
                modalities.append("text")
            if llm_out.audio.strip():
                modalities.append("audio")
            if not modalities:
                modalities = ["vision", "text"]

            level = llm_out.level.strip().lower()
            if level not in {"event", "scene", "chapter"}:
                level = "event"

            plan = QueryPlan(
                raw_query=normalized,
                sub_queries=tuple(
                    p
                    for p in (visual_en, speech, llm_out.ocr.strip(), llm_out.audio.strip())
                    if p
                ),
                filters={"non_english": non_en, "has_tamil": bool(_TAMIL_RE.search(normalized))},
                modalities=tuple(modalities),
                visual=llm_out.visual.strip() or visual_en,
                visual_en=visual_en,
                speech=speech,
                ocr=llm_out.ocr.strip(),
                audio=llm_out.audio.strip(),
                entities=merged_entities,
                anchor=llm_out.anchor.strip(),
                relation=llm_out.relation.strip().lower(),
                level=level,
            )
            if use_cache:
                self._cache_put(cache_key, plan)
        except TimeoutError:
            timed_out = True
            used_fallback = True
            plan = _heuristic_fallback_plan(normalized, matched_entities=matched_entities)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            logger.debug("QueryPlanner LLM fallback (%s): %s", type(exc).__name__, exc)
            used_fallback = True
            plan = _heuristic_fallback_plan(normalized, matched_entities=matched_entities)

        return PlannerResult(
            plan=plan,
            cache_hit=False,
            timed_out=timed_out,
            used_fallback=used_fallback,
            siglip_query_en=plan.visual_en or ("" if is_non_english_query(normalized) else plan.visual),
            bge_query_multilingual=plan.raw_query,
        )


__all__ = [
    "DEFAULT_PLANNER_CACHE_SIZE",
    "DEFAULT_PLANNER_ENDPOINT",
    "DEFAULT_PLANNER_MODEL",
    "DEFAULT_PLANNER_TIMEOUT_S",
    "PLANNER_JSON_SCHEMA",
    "PLANNER_RESPONSE_FORMAT",
    "LLMQueryPlanPayload",
    "PlannerResult",
    "QueryPlanner",
    "is_non_english_query",
]
