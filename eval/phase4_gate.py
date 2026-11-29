from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.request
import uuid
from typing import Any

import numpy as np
from qdrant_client import models

from packages.core.config import (
    ManifestMismatchError,
    ModelManifest,
    Settings,
    verify_manifest,
)
from packages.core.vector import QdrantVectorIndex, deterministic_point_id


def estimate_int8_segment_ram_bytes(
    num_points: int = 7300,
    *,
    siglip_dim: int = 1152,
    bge_dim: int = 1024,
    clap_dim: int = 512,
    hnsw_m: int = 16,
) -> dict[str, float]:
    """Estimate RAM footprint for scalar int8 quantized vectors + HNSW graph (fp32 on disk)."""
    total_dims = siglip_dim + bge_dim + clap_dim
    # int8 quantized vectors: 1 byte per dim + ~8 bytes scale/offset overhead per vector
    quant_vec_bytes = num_points * (total_dims + 3 * 8)
    # 3 dense HNSW graphs (m=16 -> ~2*m*4 bytes per node average in upper+ground layers)
    hnsw_bytes = num_points * 3 * (hnsw_m * 2 * 4)
    total_bytes = quant_vec_bytes + hnsw_bytes
    return {
        "num_points": float(num_points),
        "quantized_vectors_mb": round(quant_vec_bytes / (1024 * 1024), 3),
        "hnsw_graph_mb": round(hnsw_bytes / (1024 * 1024), 3),
        "estimated_total_ram_mb": round(total_bytes / (1024 * 1024), 3),
        "unquantized_fp32_vectors_mb": round(
            (num_points * total_dims * 4) / (1024 * 1024), 3
        ),
    }


def _fetch_qdrant_metrics_text(qdrant_url: str) -> str | None:
    url = qdrant_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except OSError:
        return None


def _parse_process_rss_mb(metrics_text: str | None) -> float | None:
    if not metrics_text:
        return None
    for line in metrics_text.splitlines():
        if line.startswith("process_resident_memory_bytes "):
            val = float(line.split()[-1])
            return round(val / (1024 * 1024), 3)
    return None


async def run_phase4_gate(
    *,
    qdrant_url: str | None = None,
    num_points: int = 7300,
) -> dict[str, Any]:
    """Run live Phase 4 Gate checks against Qdrant and ModelManifest lock."""
    cfg = Settings()
    target_url = qdrant_url or cfg.qdrant_url
    manifest = ModelManifest()
    bench_col = f"phase4_bench_{uuid.uuid4().hex[:8]}"
    bench_col_v2 = f"{bench_col}_v2"
    alias_name = f"phase4_alias_{uuid.uuid4().hex[:8]}"

    async with QdrantVectorIndex(url=target_url, manifest=manifest) as q_index:
        await q_index.ensure_all_collections()
        await q_index.verify_manifest_lock(manifest)

        # Verify mismatched manifest refuses without deleting collections
        mismatched = ModelManifest(vision_dim=768)
        mismatch_refused = False
        try:
            verify_manifest(manifest, mismatched)
        except ManifestMismatchError:
            mismatch_refused = True

        qdrant_mismatch_refused = False
        try:
            await q_index.verify_manifest_lock(mismatched)
        except ManifestMismatchError:
            qdrant_mismatch_refused = True

        # Benchmark ~7,300 points (8-hour video equivalent) in an isolated int8 collection
        rss_before_mb = _parse_process_rss_mb(_fetch_qdrant_metrics_text(target_url))
        seg_spec = q_index.specs["segments"]
        await q_index.ensure_collection(seg_spec, physical_name=bench_col)
        await q_index.ensure_collection(seg_spec, physical_name=bench_col_v2)

        rng = np.random.default_rng(42)
        t0 = time.perf_counter()
        batch_size = 250
        lib_id = str(uuid.uuid4())
        vid_id = str(uuid.uuid4())

        for start in range(0, num_points, batch_size):
            count = min(batch_size, num_points - start)
            sig = rng.normal(size=(count, 1152)).astype(np.float32)
            sig /= np.maximum(np.linalg.norm(sig, axis=1, keepdims=True), 1e-12)
            bge = rng.normal(size=(count, 1024)).astype(np.float32)
            bge /= np.maximum(np.linalg.norm(bge, axis=1, keepdims=True), 1e-12)
            clap = rng.normal(size=(count, 512)).astype(np.float32)
            clap /= np.maximum(np.linalg.norm(clap, axis=1, keepdims=True), 1e-12)

            pts = [
                {
                    "id": deterministic_point_id("bench_event", f"{vid_id}:{start + i}"),
                    "vector": {
                        "siglip": sig[i].tolist(),
                        "bge_m3": bge[i].tolist(),
                        "bge_m3_sparse": {
                            "indices": [100 + (i % 50), 500 + (i % 70)],
                            "values": [0.8, 0.4],
                        },
                        "clap": clap[i].tolist(),
                    },
                    "payload": {
                        "library_id": lib_id,
                        "video_id": vid_id,
                        "level": "event",
                        "start_ms": (start + i) * 4000,
                        "end_ms": (start + i + 1) * 4000,
                        "entity_ids": [],
                        "tags": ["speech"],
                    },
                }
                for i in range(count)
            ]
            await q_index.upsert(bench_col, pts, batch_size=batch_size)

        upsert_seconds = round(time.perf_counter() - t0, 3)

        # Verify rescore=True search works on quantized int8 collection
        q_vec = rng.normal(size=(1024,)).astype(np.float32)
        q_vec /= np.maximum(np.linalg.norm(q_vec), 1e-12)
        hits = await q_index.search(
            bench_col,
            q_vec.tolist(),
            limit=5,
            using="bge_m3",
            rescore=True,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="video_id", match=models.MatchValue(value=vid_id)
                    )
                ]
            ),
        )

        # Verify swap_alias
        await q_index.ensure_alias(bench_col, alias_name)
        await q_index.swap_alias(bench_col, bench_col_v2, alias_name)

        info = await q_index.client.get_collection(bench_col)
        rss_after_mb = _parse_process_rss_mb(_fetch_qdrant_metrics_text(target_url))

        # Clean up benchmark collections
        await q_index.client.update_collection_aliases(
            change_aliases_operations=[
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias_name)
                )
            ]
        )
        await q_index.client.delete_collection(bench_col)
        await q_index.client.delete_collection(bench_col_v2)

        ram_est = estimate_int8_segment_ram_bytes(num_points=num_points)
        rss_delta_mb = (
            round(rss_after_mb - rss_before_mb, 3)
            if rss_before_mb is not None and rss_after_mb is not None
            else None
        )

        return {
            "qdrant_url": target_url,
            "collections_ready": list(q_index.specs.keys()),
            "points_upserted": info.points_count,
            "upsert_seconds": upsert_seconds,
            "search_rescore_hits": len(hits),
            "ram_estimate": ram_est,
            "qdrant_rss_before_mb": rss_before_mb,
            "qdrant_rss_after_mb": rss_after_mb,
            "qdrant_rss_delta_mb": rss_delta_mb,
            "manifest_mismatch_refused": mismatch_refused and qdrant_mismatch_refused,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Gate runner")
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--points", type=int, default=7300)
    args = parser.parse_args()
    out = asyncio.run(run_phase4_gate(qdrant_url=args.qdrant_url, num_points=args.points))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
