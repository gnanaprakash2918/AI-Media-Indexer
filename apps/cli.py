from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from apps.api.agent import run_haven_agent, run_vrag_qa
from apps.api.mcp_server import run_mcp_stdio
from apps.api.routes.ingest import _register_local_file
from apps.api.routes.search import SearchRequest, execute_hybrid_search
from apps.worker.adapters import EmbeddingGemma2Adapter
from packages.core.config import get_settings
from packages.core.db import create_engine, create_session_factory, session_scope
from packages.core.storage import LocalObjectStore
from packages.core.vector import QdrantVectorIndex


async def _run_ingest(target: Path, domain: str) -> None:
    settings = get_settings()
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    store = LocalObjectStore(settings.object_store_path)
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    try:
        async with session_scope(factory) as session:
            for p in files:
                vid, dedup = await _register_local_file(
                    src_path=p,
                    title=p.stem,
                    domain=domain,
                    source_path=str(p),
                    session=session,
                    object_store=store,
                    settings=settings,
                )
                print(json.dumps({"video_id": str(vid.id), "title": vid.title, "deduplicated": dedup}))
    finally:
        await engine.dispose()


async def _run_search(query: str, limit: int) -> None:
    settings = get_settings()
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    store = LocalObjectStore(settings.object_store_path)
    embedder = EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    try:
        res = await execute_hybrid_search(
            SearchRequest(query=query, limit=limit),
            embedder=embedder,
            qdrant=qdrant,
            db_factory=factory,
            object_store=store,
            settings=settings,
        )
        print(res.model_dump_json(indent=2))
    finally:
        await qdrant.close()
        await engine.dispose()


async def _run_ask(question: str, mode: str) -> None:
    settings = get_settings()
    engine = create_engine(settings.postgres_dsn)
    factory = create_session_factory(engine)
    store = LocalObjectStore(settings.object_store_path)
    embedder = EmbeddingGemma2Adapter(
        model_id=settings.embedding_model,
        dim=settings.embedding_dim,
        dtype=settings.embedding_dtype,
    )
    qdrant = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    try:
        if mode == "vrag":
            ans = await run_vrag_qa(
                question,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=factory,
                object_store=store,
                settings=settings,
            )
            print(json.dumps({"mode": "vrag", "answer": ans.answer, "citations": ans.citations}, indent=2))
        else:
            hav = await run_haven_agent(
                question,
                embedder=embedder,
                qdrant=qdrant,
                db_factory=factory,
                object_store=store,
                settings=settings,
            )
            print(json.dumps({"mode": "haven", "answer": hav.answer, "citations": hav.citations, "iterations": hav.iterations}, indent=2))
    finally:
        await qdrant.close()
        await engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(prog="ami", description="AI-Media-Indexer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("ingest", help="Register a file or directory for indexing")
    p_in.add_argument("path", type=Path)
    p_in.add_argument("--domain", default="general")

    p_s = sub.add_parser("search", help="Hybrid multimodal video search")
    p_s.add_argument("query")
    p_s.add_argument("--limit", type=int, default=10)

    p_a = sub.add_parser("ask", help="Ask a question using vrag or HAVEN")
    p_a.add_argument("question")
    p_a.add_argument("--mode", choices=["vrag", "haven"], default="vrag")

    sub.add_parser("mcp", help="Run MCP JSON-RPC stdio server")

    args = parser.parse_args()
    if args.cmd == "ingest":
        asyncio.run(_run_ingest(args.path, args.domain))
    elif args.cmd == "search":
        asyncio.run(_run_search(args.query, args.limit))
    elif args.cmd == "ask":
        asyncio.run(_run_ask(args.question, args.mode))
    elif args.cmd == "mcp":
        asyncio.run(run_mcp_stdio())
    return 0


if __name__ == "__main__":
    sys.exit(main())
