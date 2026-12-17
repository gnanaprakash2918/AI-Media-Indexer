from __future__ import annotations

import json
import logging
from collections import OrderedDict

import httpx

from apps.worker.adapters.vllm_client import _parse_json_payload, resolve_chat_completions_url
from packages.core.domain import QueryPlan

logger = logging.getLogger(__name__)


class QueryPlanner:
    """Cached Gemma 4 vLLM query decomposer with deterministic rule fallback."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8001/v1",
        model: str = "google/gemma-4-12b",
        api_key: str = "",
        cache_size: int = 512,
        timeout_s: float = 3.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = resolve_chat_completions_url(base_url)
        self.model = model
        self.api_key = api_key
        self.cache_size = cache_size
        self.timeout_s = timeout_s
        self._client = client
        self._cache: OrderedDict[str, QueryPlan] = OrderedDict()

    @staticmethod
    def deterministic_fallback(query: str) -> QueryPlan:
        return QueryPlan(raw_query=query, visual=query, speech=query, ocr=query, audio=query)

    async def plan(self, query: str, *, use_llm: bool = True) -> QueryPlan:
        key = query.strip()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        if not use_llm or len(key.split()) <= 3:
            plan = self.deterministic_fallback(key)
            self._remember(key, plan)
            return plan

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Decompose a video search query into modalities. Return ONLY JSON: "
                        '{"visual": str, "speech": str, "ocr": str, "audio": str, '
                        '"entities": [str], "temporal_relation": null|"before"|"after"|"within"|"first"|"last"|"count"}.'
                    ),
                },
                {"role": "user", "content": key},
            ],
        }
        try:
            if self._client is not None:
                resp = await self._client.post(self.url, json=payload, headers=headers, timeout=self.timeout_s)
                resp.raise_for_status()
                raw = str((resp.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
            else:
                async with httpx.AsyncClient(timeout=self.timeout_s) as http:
                    resp = await http.post(self.url, json=payload, headers=headers)
                    resp.raise_for_status()
                    raw = str((resp.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
            parsed = _parse_json_payload(raw)
            parsed["raw_query"] = key
            plan = QueryPlan.model_validate(parsed)
        except Exception as exc:
            logger.debug("QueryPlanner fallback for %r: %s", key, exc)
            plan = self.deterministic_fallback(key)

        self._remember(key, plan)
        return plan

    def _remember(self, key: str, plan: QueryPlan) -> None:
        self._cache[key] = plan
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
