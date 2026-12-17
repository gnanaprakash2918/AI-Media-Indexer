from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from apps.api.deps import get_db_factory, get_object_store
from apps.worker.media.redactor import RedactRegion, export_clip_with_redaction
from packages.core.db import (
    EntityTrack,
    Event,
    ExportJob,
    FeedbackItem,
    MediaAsset,
    SavedSearch,
    TranscriptSegment,
    session_scope,
)
from packages.core.storage import ObjectStore

router = APIRouter(tags=["review"])


class EventEditRequest(BaseModel):
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, gt=0)
    caption: str | None = None
    ocr_text: str | None = None


class MergeEventsRequest(BaseModel):
    event_ids: list[uuid.UUID] = Field(min_length=2)


class SplitEventRequest(BaseModel):
    split_ms: int = Field(gt=0)


class TranscriptEditRequest(BaseModel):
    text: str | None = None
    speaker_id: str | None = None


class FeedbackRequest(BaseModel):
    video_id: uuid.UUID
    event_id: uuid.UUID | None = None
    query: str = ""
    verdict: Literal["correct", "wrong", "note"]
    note: str = ""


class SavedSearchRequest(BaseModel):
    name: str = Field(min_length=1, max_length=256)
    query: str = Field(min_length=1)
    filters: dict[str, Any] = Field(default_factory=dict)


class ManualRedactBox(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class ExportRequest(BaseModel):
    video_id: uuid.UUID
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    redaction_mode: Literal["blur", "pixelate", "solid"] = "blur"
    redact_entity_ids: list[uuid.UUID] = Field(default_factory=list)
    manual_boxes: list[ManualRedactBox] = Field(default_factory=list)
    fast_copy: bool = False


@router.patch("/events/{event_id}")
async def update_event(
    event_id: uuid.UUID,
    body: EventEditRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        ev = await session.scalar(select(Event).where(Event.id == event_id))
        if ev is None:
            raise HTTPException(status_code=404, detail="Event not found")
        if body.start_ms is not None:
            ev.start_ms = body.start_ms
        if body.end_ms is not None:
            ev.end_ms = body.end_ms
        if ev.end_ms <= ev.start_ms:
            raise HTTPException(status_code=400, detail="end_ms must be greater than start_ms")
        if body.caption is not None:
            ev.caption = body.caption
        if body.ocr_text is not None:
            ev.ocr_text = body.ocr_text
        full_txt = " ".join(p for p in (ev.caption, ev.ocr_text, ev.transcript_text) if p).strip()
        ev.search_tsv = func.to_tsvector("simple", full_txt) if full_txt else None
        return {
            "id": str(ev.id),
            "start_ms": ev.start_ms,
            "end_ms": ev.end_ms,
            "caption": ev.caption,
            "ocr_text": ev.ocr_text,
        }


@router.post("/events/merge")
async def merge_events(
    body: MergeEventsRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        evs = list(
            (
                await session.scalars(
                    select(Event).where(Event.id.in_(body.event_ids)).order_by(Event.start_ms.asc())
                )
            ).all()
        )
        if len(evs) < 2:
            raise HTTPException(status_code=404, detail="Need at least 2 existing events to merge")
        primary = evs[0]
        primary.start_ms = min(e.start_ms for e in evs)
        primary.end_ms = max(e.end_ms for e in evs)
        primary.caption = " ".join(e.caption for e in evs if e.caption).strip()
        primary.transcript_text = " ".join(e.transcript_text for e in evs if e.transcript_text).strip()
        primary.ocr_text = " ".join(e.ocr_text for e in evs if e.ocr_text).strip()
        full_txt = " ".join(
            p for p in (primary.caption, primary.ocr_text, primary.transcript_text) if p
        ).strip()
        primary.search_tsv = func.to_tsvector("simple", full_txt) if full_txt else None

        drop_ids = [e.id for e in evs[1:]]
        await session.execute(delete(Event).where(Event.id.in_(drop_ids)))
        return {"merged_id": str(primary.id), "start_ms": primary.start_ms, "end_ms": primary.end_ms}


@router.post("/events/{event_id}/split")
async def split_event(
    event_id: uuid.UUID,
    body: SplitEventRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        ev = await session.scalar(select(Event).where(Event.id == event_id))
        if ev is None:
            raise HTTPException(status_code=404, detail="Event not found")
        if not (ev.start_ms < body.split_ms < ev.end_ms):
            raise HTTPException(status_code=400, detail="split_ms must lie strictly inside event span")

        orig_end = ev.end_ms
        ev.end_ms = body.split_ms
        second = Event(
            video_id=ev.video_id,
            chunk_id=ev.chunk_id,
            start_ms=body.split_ms,
            end_ms=orig_end,
            best_frame_ms=(body.split_ms + orig_end) // 2,
            caption=ev.caption,
            ocr_text=ev.ocr_text,
            transcript_text=ev.transcript_text,
            metadata_json=ev.metadata_json,
            manifest_hash=ev.manifest_hash,
        )
        session.add(second)
        await session.flush()
        return {"first_id": str(ev.id), "second_id": str(second.id)}


@router.patch("/transcripts/{segment_id}")
async def edit_transcript_segment(
    segment_id: uuid.UUID,
    body: TranscriptEditRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        seg = await session.scalar(select(TranscriptSegment).where(TranscriptSegment.id == segment_id))
        if seg is None:
            raise HTTPException(status_code=404, detail="Transcript segment not found")
        if body.text is not None:
            seg.text = body.text
        if body.speaker_id is not None:
            seg.speaker_id = body.speaker_id
        return {"id": str(seg.id), "text": seg.text, "speaker_id": seg.speaker_id}


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    body: FeedbackRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        fb = FeedbackItem(
            video_id=body.video_id,
            event_id=body.event_id,
            query=body.query,
            verdict=body.verdict,
            note=body.note,
        )
        session.add(fb)
        await session.flush()
        return {"id": str(fb.id), "verdict": fb.verdict}


@router.get("/feedback")
async def list_feedback(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    video_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    async with session_scope(db_factory) as session:
        stmt = select(FeedbackItem).order_by(FeedbackItem.created_at.desc())
        if video_id:
            stmt = stmt.where(FeedbackItem.video_id == video_id)
        rows = (await session.scalars(stmt.limit(100))).all()
        return [
            {
                "id": str(r.id),
                "video_id": str(r.video_id),
                "event_id": str(r.event_id) if r.event_id else None,
                "query": r.query,
                "verdict": r.verdict,
                "note": r.note,
            }
            for r in rows
        ]


@router.post("/saved-searches", status_code=status.HTTP_201_CREATED)
async def create_saved_search(
    body: SavedSearchRequest,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> dict[str, Any]:
    async with session_scope(db_factory) as session:
        item = SavedSearch(name=body.name, query=body.query, filters_json=body.filters)
        session.add(item)
        await session.flush()
        return {"id": str(item.id), "name": item.name, "query": item.query}


@router.get("/saved-searches")
async def list_saved_searches(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> list[dict[str, Any]]:
    async with session_scope(db_factory) as session:
        rows = (await session.scalars(select(SavedSearch).order_by(SavedSearch.created_at.desc()))).all()
        return [
            {"id": str(r.id), "name": r.name, "query": r.query, "filters": r.filters_json}
            for r in rows
        ]


@router.delete("/saved-searches/{saved_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_saved_search(
    saved_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> None:
    async with session_scope(db_factory) as session:
        await session.execute(delete(SavedSearch).where(SavedSearch.id == saved_id))


async def _run_export_job(
    job_id: uuid.UUID,
    db_factory: async_sessionmaker[AsyncSession],
    object_store: ObjectStore,
) -> None:
    async with session_scope(db_factory) as session:
        job = await session.scalar(select(ExportJob).where(ExportJob.id == job_id))
        if job is None:
            return
        job.status = "running"
        opts = dict(job.options_json or {})
        asset = await session.scalar(
            select(MediaAsset).where(
                MediaAsset.video_id == job.video_id, MediaAsset.asset_type == "proxy"
            )
        )
        if asset is None:
            asset = await session.scalar(
                select(MediaAsset).where(
                    MediaAsset.video_id == job.video_id, MediaAsset.asset_type == "original"
                )
            )
        if asset is None:
            job.status = "failed"
            job.error_message = "No source video asset found"
            return

        regions: list[RedactRegion] = [
            RedactRegion(x1=b["x1"], y1=b["y1"], x2=b["x2"], y2=b["y2"])
            for b in opts.get("manual_boxes", [])
        ]
        ent_ids = [uuid.UUID(eid) for eid in opts.get("redact_entity_ids", [])]
        if ent_ids:
            tracks = (
                await session.scalars(
                    select(EntityTrack).where(
                        EntityTrack.video_id == job.video_id,
                        EntityTrack.entity_id.in_(ent_ids),
                        EntityTrack.frame_ms >= job.start_ms,
                        EntityTrack.frame_ms <= job.end_ms,
                    )
                )
            ).all()
            for t in tracks:
                regions.append(
                    RedactRegion(
                        x1=t.x1,
                        y1=t.y1,
                        x2=t.x2,
                        y2=t.y2,
                        start_ms=max(0, t.frame_ms - 500),
                        end_ms=t.frame_ms + 500,
                    )
                )

    try:
        with tempfile.TemporaryDirectory(prefix=f"ami_exp_{job_id}_") as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "src.mp4"
            dst = tmp_dir / "export.mp4"
            await object_store.get_file(asset.object_key, src)
            await export_clip_with_redaction(
                src,
                dst,
                start_ms=job.start_ms,
                end_ms=job.end_ms,
                regions=regions,
                redaction_mode=str(opts.get("redaction_mode", "blur")),
                fast_copy=bool(opts.get("fast_copy", False)),
            )
            out_key = f"exports/{job.video_id}/{job_id}.mp4"
            await object_store.put_file(out_key, dst)

        async with session_scope(db_factory) as session:
            job = await session.scalar(select(ExportJob).where(ExportJob.id == job_id))
            if job:
                job.status = "done"
                job.object_key = out_key
    except Exception as exc:
        async with session_scope(db_factory) as session:
            job = await session.scalar(select(ExportJob).where(ExportJob.id == job_id))
            if job:
                job.status = "failed"
                job.error_message = str(exc)[:1000]


@router.post("/exports", status_code=status.HTTP_202_ACCEPTED)
async def create_export(
    body: ExportRequest,
    background_tasks: BackgroundTasks,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> dict[str, Any]:
    if body.end_ms <= body.start_ms:
        raise HTTPException(status_code=400, detail="end_ms must be greater than start_ms")
    async with session_scope(db_factory) as session:
        job = ExportJob(
            video_id=body.video_id,
            start_ms=body.start_ms,
            end_ms=body.end_ms,
            status="pending",
            options_json={
                "redaction_mode": body.redaction_mode,
                "redact_entity_ids": [str(e) for e in body.redact_entity_ids],
                "manual_boxes": [b.model_dump() for b in body.manual_boxes],
                "fast_copy": body.fast_copy,
            },
        )
        session.add(job)
        await session.flush()
        job_id = job.id
    background_tasks.add_task(_run_export_job, job_id, db_factory, object_store)
    return {"id": str(job_id), "status": "pending"}


@router.get("/exports")
async def list_exports(
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
) -> list[dict[str, Any]]:
    async with session_scope(db_factory) as session:
        jobs = (await session.scalars(select(ExportJob).order_by(ExportJob.created_at.desc()).limit(50))).all()
        return [
            {
                "id": str(j.id),
                "video_id": str(j.video_id),
                "start_ms": j.start_ms,
                "end_ms": j.end_ms,
                "status": j.status,
                "error_message": j.error_message,
            }
            for j in jobs
        ]


@router.get("/exports/{export_id}/download")
async def download_export(
    export_id: uuid.UUID,
    db_factory: Annotated[async_sessionmaker[AsyncSession], Depends(get_db_factory)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> Response:
    async with session_scope(db_factory) as session:
        job = await session.scalar(select(ExportJob).where(ExportJob.id == export_id))
        if job is None or job.status != "done" or not job.object_key:
            raise HTTPException(status_code=404, detail="Export not ready")
        key = job.object_key
    data = await object_store.get_bytes(key)
    return Response(
        content=data,
        media_type="video/mp4",
        headers={"Content-Disposition": f'attachment; filename="clip_{export_id}.mp4"'},
    )
