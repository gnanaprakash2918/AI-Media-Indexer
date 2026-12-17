from __future__ import annotations

import io
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from PIL import Image
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.routes.search import SearchRequest, execute_hybrid_search
from apps.worker.adapters import MultimodalEmbedder
from apps.worker.adapters.vllm_client import encode_image_data_url, resolve_chat_completions_url
from packages.core.config import Settings
from packages.core.domain import SearchHit
from packages.core.storage import ObjectStore
from packages.core.vector import QdrantVectorIndex


class RAGSynthesisLLM(Protocol):
    async def synthesize(
        self,
        *,
        question: str,
        context_blocks: list[str],
        frames: list[Image.Image],
    ) -> str: ...


class VLLMRAGSynthesisLLM:
    """vrag-style multimodal Gemma 4 synthesis over retrieved clips via vLLM."""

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

    async def synthesize(
        self,
        *,
        question: str,
        context_blocks: list[str],
        frames: list[Image.Image],
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Retrieved video segments:\n"
                    + "\n".join(context_blocks)
                    + f"\n\nQuestion: {question}"
                ),
            }
        ]
        for fr in frames[:6]:
            content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(fr)}})

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 512,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise video assistant. Answer strictly using ONLY the provided "
                        "video segments, timestamps, and frames. Cite exact [MM:SS] timestamps. "
                        "If evidence is insufficient, say so clearly."
                    ),
                },
                {"role": "user", "content": content},
            ],
        }
        if self._client is not None:
            r = await self._client.post(self.url, json=payload, headers=headers, timeout=45.0)
            r.raise_for_status()
            data = r.json()
        else:
            async with httpx.AsyncClient(timeout=45.0) as http:
                r = await http.post(self.url, json=payload, headers=headers)
                r.raise_for_status()
                data = r.json()
        return str((data.get("choices") or [{}])[0].get("message", {}).get("content", "")).strip()


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "vrag"
    model: str = "google/gemma-4-12b"
    hits: list[SearchHit] = field(default_factory=list)


def _fmt_mm_ss(ms: int) -> str:
    s = max(0, ms // 1000)
    m, sec = divmod(s, 60)
    return f"{m:02d}:{sec:02d}"


async def run_vrag_qa(
    question: str,
    *,
    embedder: MultimodalEmbedder,
    qdrant: QdrantVectorIndex,
    db_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
    settings: Settings,
    video_ids: list[uuid.UUID] | None = None,
    top_k: int = 6,
    llm: RAGSynthesisLLM | None = None,
) -> RAGAnswer:
    """Fast single-hop multimodal Video RAG (vrag pattern upgraded with hybrid retrieval)."""
    search_res = await execute_hybrid_search(
        SearchRequest(query=question, video_ids=video_ids, limit=top_k),
        embedder=embedder,
        qdrant=qdrant,
        db_factory=db_factory,
        object_store=object_store,
        settings=settings,
    )
    if not search_res.hits:
        return RAGAnswer(
            answer="No matching video evidence was found for this question.",
            citations=[],
            mode="vrag",
            model=settings.vllm_model,
            hits=[],
        )

    context_blocks: list[str] = []
    frames: list[Image.Image] = []
    citations: list[dict[str, Any]] = []

    for idx, hit in enumerate(search_res.hits, start=1):
        spk = f" | Speakers: {', '.join(hit.speakers)}" if hit.speakers else ""
        context_blocks.append(
            f"[{idx}] video={hit.video_id} [{_fmt_mm_ss(hit.start_ms)}-{_fmt_mm_ss(hit.end_ms)}]{spk}: {hit.snippet or '(visual segment)'}"
        )
        citations.append(
            {
                "video_id": str(hit.video_id),
                "event_id": str(hit.event_id) if hit.event_id else None,
                "start_ms": hit.start_ms,
                "end_ms": hit.end_ms,
                "label": hit.snippet[:120],
            }
        )
        if hit.event_id is not None:
            kf_key = f"videos/{hit.video_id}/keyframes/{hit.event_id}.webp"
            if await object_store.exists(kf_key):
                raw = await object_store.get_bytes(kf_key)
                frames.append(Image.open(io.BytesIO(raw)).convert("RGB"))

    synth = llm or VLLMRAGSynthesisLLM(
        base_url=settings.vllm_base_url,
        model=settings.vllm_model,
        api_key=settings.vllm_api_key,
    )
    answer = await synth.synthesize(question=question, context_blocks=context_blocks, frames=frames)
    return RAGAnswer(
        answer=answer,
        citations=citations,
        mode="vrag",
        model=settings.vllm_model,
        hits=search_res.hits,
    )
