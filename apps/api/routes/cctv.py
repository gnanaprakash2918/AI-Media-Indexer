from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.routes.ingest import get_db_session
from apps.api.routes.search import _get_qdrant_index
from apps.worker.cctv.analytics import normalize_license_plate, plate_trigram_similarity
from apps.worker.cctv.partitioning import (
    enforce_retention_policy,
    ensure_day_partitions,
)
from apps.worker.cctv.wall_clock import video_offset_to_wall_clock
from packages.core.auth import record_audit_log
from packages.core.db.models import CctvRuleEvent, Library, OcrSpan, Video

router = APIRouter(tags=["cctv"])


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class ReidSearchRequest(BaseModel):
    vector: list[float] = Field(min_length=1)
    camera_id: str | None = None
    limit: int = Field(default=20, ge=1, le=100)


class PartitionMaintainRequest(BaseModel):
    retention_days: int = Field(default=30, ge=1, le=3650)
    days_ahead: int = Field(default=7, ge=1, le=90)


@router.get("/libraries/{library_id}/cctv/search")
async def search_cctv(
    library_id: UUID,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    plate: Annotated[str | None, Query()] = None,
    rule_type: Annotated[str | None, Query()] = None,
    camera_id: Annotated[str | None, Query()] = None,
    after: Annotated[datetime | None, Query()] = None,
    before: Annotated[datetime | None, Query()] = None,
    min_trigram_sim: Annotated[float, Query(ge=0.0, le=1.0)] = 0.25,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """Query CCTV license plates (trigram), wall-clock windows, and rule events."""
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library {library_id} not found",
        )

    after_utc = _ensure_utc(after)
    before_utc = _ensure_utc(before)

    plate_hits: list[dict[str, Any]] = []
    if plate:
        norm_q = normalize_license_plate(plate) or re_sub_alnum(plate)
        ocr_stmt = (
            select(OcrSpan, Video)
            .join(Video, OcrSpan.video_id == Video.id)
            .where(Video.library_id == library_id, OcrSpan.kind == "license_plate")
        )
        if camera_id:
            ocr_stmt = ocr_stmt.where(Video.camera_id == camera_id)
        rows = list((await session.execute(ocr_stmt)).all())
        for span_row, vid in rows:
            candidate_txt = str(span_row.text or "")
            sim = plate_trigram_similarity(norm_q, candidate_txt)
            if norm_q and norm_q in candidate_txt:
                sim = max(sim, 0.95)
            if sim < min_trigram_sim:
                continue
            start_ms = int(span_row.span.lower or 0)
            end_ms = int(span_row.span.upper or start_ms + 1)
            base_dt = vid.captured_at or vid.created_at
            wall_dt = video_offset_to_wall_clock(base_dt, start_ms) if base_dt else None
            if wall_dt is not None:
                if after_utc is not None and wall_dt < after_utc:
                    continue
                if before_utc is not None and wall_dt > before_utc:
                    continue
            plate_hits.append(
                {
                    "id": str(span_row.id),
                    "video_id": str(vid.id),
                    "camera_id": vid.camera_id,
                    "plate": candidate_txt,
                    "raw_text": span_row.text,
                    "similarity": round(sim, 4),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "wall_clock_utc": wall_dt.isoformat() if wall_dt else None,
                    "bbox": span_row.bbox,
                }
            )
        plate_hits.sort(key=lambda item: item["similarity"], reverse=True)
        plate_hits = plate_hits[:limit]

    rule_stmt = (
        select(CctvRuleEvent)
        .where(CctvRuleEvent.library_id == library_id)
        .order_by(CctvRuleEvent.occurred_at.desc())
        .limit(limit)
    )
    if rule_type:
        rule_stmt = rule_stmt.where(CctvRuleEvent.rule_type == rule_type)
    if camera_id:
        rule_stmt = rule_stmt.where(CctvRuleEvent.camera_id == camera_id)
    if after_utc is not None:
        rule_stmt = rule_stmt.where(CctvRuleEvent.occurred_at >= after_utc)
    if before_utc is not None:
        rule_stmt = rule_stmt.where(CctvRuleEvent.occurred_at <= before_utc)

    rule_rows = list((await session.scalars(rule_stmt)).all())
    rule_hits = [
        {
            "id": str(ev.id),
            "video_id": str(ev.video_id),
            "camera_id": ev.camera_id,
            "rule_type": ev.rule_type,
            "track_id": ev.track_id,
            "severity": ev.severity,
            "occurred_at": ev.occurred_at.isoformat(),
            "start_ms": int(ev.span.lower or 0),
            "end_ms": int(ev.span.upper or 0),
            "bbox": ev.bbox,
            "metadata": ev.metadata_json,
        }
        for ev in rule_rows
    ]

    # Wall-clock matching videos when neither plate nor rule_type narrowed it exclusively
    vid_stmt = select(Video).where(Video.library_id == library_id)
    if camera_id:
        vid_stmt = vid_stmt.where(Video.camera_id == camera_id)
    if after_utc is not None or before_utc is not None:
        videos_all = list((await session.scalars(vid_stmt)).all())
        wall_videos: list[dict[str, Any]] = []
        for vid in videos_all:
            base = _ensure_utc(vid.captured_at or vid.created_at)
            if base is None:
                continue
            vid_end = video_offset_to_wall_clock(base, vid.duration_ms)
            if after_utc is not None and vid_end < after_utc:
                continue
            if before_utc is not None and base > before_utc:
                continue
            wall_videos.append(
                {
                    "video_id": str(vid.id),
                    "camera_id": vid.camera_id,
                    "captured_at": base.isoformat(),
                    "end_at": vid_end.isoformat(),
                    "duration_ms": vid.duration_ms,
                }
            )
    else:
        wall_videos = []

    principal = getattr(request.state, "principal", None)
    await record_audit_log(
        session,
        library_id=library_id,
        actor_id=principal.subject if principal else "anonymous",
        action="cctv_search",
        resource_type="cctv",
        query_text=plate or rule_type or (after_utc.isoformat() if after_utc else None),
        client_ip=request.client.host if request.client else None,
        metadata={
            "plate": plate,
            "rule_type": rule_type,
            "camera_id": camera_id,
            "plate_hits": len(plate_hits),
            "rule_hits": len(rule_hits),
        },
    )
    await session.commit()

    return {
        "library_id": str(library_id),
        "plate_hits": plate_hits,
        "rule_events": rule_hits,
        "wall_clock_videos": wall_videos,
    }


@router.post("/libraries/{library_id}/cctv/reid-search")
async def search_cctv_reid(
    library_id: UUID,
    body: ReidSearchRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    """Search CCTV Re-ID 512-d vectors scoped strictly to `library_id` and audit every query."""
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library {library_id} not found",
        )

    q_index = _get_qdrant_index(request)
    if q_index is None:
        raise HTTPException(status_code=503, detail="Qdrant vector index unavailable")

    q_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="library_id",
                match=models.MatchValue(value=str(library_id)),
            )
        ]
    )
    hits = await q_index.search(
        "reid",
        body.vector,
        limit=body.limit,
        query_filter=q_filter,
    )
    principal = getattr(request.state, "principal", None)
    await record_audit_log(
        session,
        library_id=library_id,
        actor_id=principal.subject if principal else "anonymous",
        action="cctv_reid_search",
        resource_type="reid",
        client_ip=request.client.host if request.client else None,
        metadata={"limit": body.limit, "hit_count": len(hits), "camera_id": body.camera_id},
    )
    await session.commit()

    return {
        "library_id": str(library_id),
        "hits": [
            {
                "id": str(h.get("id", "")),
                "score": float(h.get("score", 0.0)),
                "payload": dict(h.get("payload") or {}),
            }
            for h in hits
        ],
    }


@router.post("/libraries/{library_id}/cctv/partitions/maintain")
async def maintain_cctv_partitions(
    library_id: UUID,
    body: PartitionMaintainRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")
    created = await ensure_day_partitions(session, days_ahead=body.days_ahead)
    dropped = await enforce_retention_policy(session, retention_days=body.retention_days)
    await session.commit()
    return {"created_partitions": created, "dropped_partitions": dropped}


def re_sub_alnum(text_val: str) -> str:
    return "".join(ch for ch in (text_val or "").upper() if ch.isalnum())


__all__ = ["router"]
