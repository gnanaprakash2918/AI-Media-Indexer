from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.routes.ingest import get_db_session
from packages.core.auth import ensure_library_authorized
from packages.core.db.models import EvalQuery, Event, Feedback, Library, Video, ms_range

router = APIRouter(tags=["feedback"])

RawFeedbackAction = Literal[
    "approve",
    "approved",
    "reject",
    "rejected",
    "nudge",
    "nudged",
]
CanonicalFeedbackAction = Literal["approve", "reject", "nudge"]


def _normalize_action(action: RawFeedbackAction) -> CanonicalFeedbackAction:
    if action in ("approve", "approved"):
        return "approve"
    if action in ("reject", "rejected"):
        return "reject"
    return "nudge"


class FeedbackSpan(BaseModel):
    start_ms: int
    end_ms: int


class FeedbackCreateRequest(BaseModel):
    library_id: UUID
    video_id: UUID | None = None
    event_id: UUID | None = None
    query_text: str | None = None
    action: RawFeedbackAction
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    nudged_start_ms: int | None = Field(default=None, ge=0)
    nudged_end_ms: int | None = Field(default=None, ge=0)
    rating: int | None = Field(default=None, ge=-1, le=5)
    label: str | None = None
    comment: str | None = None
    modalities: list[str] = Field(default_factory=list)
    domain: str | None = None
    language: str | None = None
    promote_to_eval: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class FeedbackResponse(BaseModel):
    feedback_id: UUID
    library_id: UUID
    video_id: UUID | None = None
    event_id: UUID | None = None
    action: CanonicalFeedbackAction
    rating: int
    label: str
    query_text: str | None = None
    span: FeedbackSpan | None = None
    promoted_eval_query_id: UUID | None = None
    created_at: datetime


class EvalQueryItem(BaseModel):
    id: UUID
    library_id: UUID | None = None
    video_id: UUID | None = None
    external_query_id: str | None = None
    query_text: str
    gt_span: FeedbackSpan
    modalities: list[str] = Field(default_factory=list)
    domain: str | None = None
    language: str | None = None
    notes: str | None = None
    created_at: datetime


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_feedback(
    body: FeedbackCreateRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> FeedbackResponse:
    """Record approve/reject/nudged bounds into Postgres `feedback` and promote verified items to `eval_queries`."""
    ensure_library_authorized(request, body.library_id)
    library = await session.get(Library, body.library_id)
    if library is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library {body.library_id} not found",
        )

    resolved_video_id = body.video_id
    if resolved_video_id is not None:
        video = await session.scalar(
            select(Video).where(
                Video.id == resolved_video_id, Video.library_id == body.library_id
            )
        )
        if video is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Video {resolved_video_id} not found in library {body.library_id}",
            )

    if body.event_id is not None:
        event = await session.get(Event, body.event_id)
        if event is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Event {body.event_id} not found",
            )
        ev_video = await session.get(Video, event.video_id)
        if ev_video is None or ev_video.library_id != body.library_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Event {body.event_id} does not belong to library {body.library_id}",
            )
        if resolved_video_id is not None and event.video_id != resolved_video_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Event {body.event_id} does not belong to video {resolved_video_id}",
            )
        resolved_video_id = event.video_id

    action = _normalize_action(body.action)
    eff_start = body.nudged_start_ms if body.nudged_start_ms is not None else body.start_ms
    eff_end = body.nudged_end_ms if body.nudged_end_ms is not None else body.end_ms

    if (eff_start is None) != (eff_end is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Both start_ms and end_ms must be provided together",
        )
    if eff_start is not None and eff_end is not None and eff_end < eff_start:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="end_ms must be >= start_ms",
        )
    if action == "nudge" and (eff_start is None or eff_end is None or eff_end <= eff_start):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Nudged feedback requires valid start_ms < end_ms",
        )

    default_rating = -1 if action == "reject" else 1
    rating = body.rating if body.rating is not None else default_rating
    label = (body.label or action).strip() or action

    meta = dict(body.metadata or {})
    meta["action"] = action
    if action == "nudge":
        if body.start_ms is not None:
            meta.setdefault("original_start_ms", body.start_ms)
        if body.end_ms is not None:
            meta.setdefault("original_end_ms", body.end_ms)
        meta["nudged"] = True

    span_range = ms_range(eff_start, eff_end) if eff_start is not None and eff_end is not None else None
    clean_query = body.query_text.strip() if body.query_text else None

    fb = Feedback(
        library_id=body.library_id,
        video_id=resolved_video_id,
        event_id=body.event_id,
        query_text=clean_query,
        span=span_range,
        rating=rating,
        label=label,
        comment=body.comment,
        metadata_json=meta,
    )
    session.add(fb)
    await session.flush()

    promoted_id: UUID | None = None
    should_promote = (
        body.promote_to_eval
        and action in ("approve", "nudge")
        and rating > 0
        and bool(clean_query)
        and eff_start is not None
        and eff_end is not None
        and eff_end > eff_start
    )
    if should_promote and clean_query is not None and eff_start is not None and eff_end is not None:
        gt_span = ms_range(eff_start, eff_end)
        existing_eval = await session.scalar(
            select(EvalQuery).where(
                EvalQuery.library_id == body.library_id,
                EvalQuery.video_id == resolved_video_id,
                EvalQuery.query_text == clean_query,
                EvalQuery.gt_span == gt_span,
            )
        )
        if existing_eval is not None:
            promoted_id = existing_eval.id
        else:
            eval_row = EvalQuery(
                library_id=body.library_id,
                video_id=resolved_video_id,
                external_query_id=f"feedback:{fb.id}",
                query_text=clean_query,
                gt_span=gt_span,
                modalities=list(body.modalities or ["vision", "text"]),
                domain=body.domain,
                language=body.language,
                notes=body.comment or f"Promoted from review feedback ({action})",
            )
            session.add(eval_row)
            await session.flush()
            promoted_id = eval_row.id

    await session.commit()
    await session.refresh(fb)

    return FeedbackResponse(
        feedback_id=fb.id,
        library_id=fb.library_id,
        video_id=fb.video_id,
        event_id=fb.event_id,
        action=action,
        rating=fb.rating,
        label=fb.label or action,
        query_text=fb.query_text,
        span=(
            FeedbackSpan(start_ms=eff_start, end_ms=eff_end)
            if eff_start is not None and eff_end is not None
            else None
        ),
        promoted_eval_query_id=promoted_id,
        created_at=fb.created_at,
    )


@router.get("/feedback", response_model=list[FeedbackResponse])
async def list_feedback(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    video_id: Annotated[UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[FeedbackResponse]:
    """List recorded feedback entries scoped to `library_id`."""
    stmt = (
        select(Feedback)
        .where(Feedback.library_id == library_id)
        .order_by(Feedback.created_at.desc())
        .limit(limit)
    )
    if video_id is not None:
        stmt = stmt.where(Feedback.video_id == video_id)
    rows = list((await session.scalars(stmt)).all())

    out: list[FeedbackResponse] = []
    for row in rows:
        raw_action = (row.metadata_json or {}).get("action") or row.label or (
            "reject" if row.rating < 0 else "approve"
        )
        norm_action: CanonicalFeedbackAction = (
            "reject"
            if raw_action in ("reject", "rejected")
            else "nudge"
            if raw_action in ("nudge", "nudged")
            else "approve"
        )
        span = (
            FeedbackSpan(
                start_ms=int(row.span.lower or 0),
                end_ms=int(row.span.upper or 0),
            )
            if row.span is not None
            else None
        )
        out.append(
            FeedbackResponse(
                feedback_id=row.id,
                library_id=row.library_id,
                video_id=row.video_id,
                event_id=row.event_id,
                action=norm_action,
                rating=row.rating,
                label=row.label or norm_action,
                query_text=row.query_text,
                span=span,
                promoted_eval_query_id=None,
                created_at=row.created_at,
            )
        )
    return out


@router.get("/eval-queries", response_model=list[EvalQueryItem])
async def list_eval_queries(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[EvalQueryItem]:
    """List promoted gold evaluation queries for a library."""
    rows = list(
        (
            await session.scalars(
                select(EvalQuery)
                .where(EvalQuery.library_id == library_id)
                .order_by(EvalQuery.created_at.desc())
                .limit(limit)
            )
        ).all()
    )
    return [
        EvalQueryItem(
            id=eq.id,
            library_id=eq.library_id,
            video_id=eq.video_id,
            external_query_id=eq.external_query_id,
            query_text=eq.query_text,
            gt_span=FeedbackSpan(
                start_ms=int(eq.gt_span.lower or 0),
                end_ms=int(eq.gt_span.upper or 0),
            ),
            modalities=list(eq.modalities or []),
            domain=eq.domain,
            language=eq.language,
            notes=eq.notes,
            created_at=eq.created_at,
        )
        for eq in rows
    ]


__all__ = [
    "CanonicalFeedbackAction",
    "EvalQueryItem",
    "FeedbackCreateRequest",
    "FeedbackResponse",
    "FeedbackSpan",
    "create_feedback",
    "list_eval_queries",
    "list_feedback",
    "router",
]
