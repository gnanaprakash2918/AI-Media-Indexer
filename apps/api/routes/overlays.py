from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.routes.ingest import get_db_session, get_object_store
from apps.api.routes.media import _get_scoped_video
from packages.core.db.models import (
    Appearance,
    CanonicalEntity,
    Chapter,
    ChunkState,
    EntityEventCaption,
    Event,
    EventLink,
    FaceTrack,
    ObjectTrack,
    OcrSpan,
    Scene,
    SpeakerTurn,
    TranscriptSegment,
    Video,
    Voice,
    ms_range,
)
from packages.core.ports import ObjectStore

router = APIRouter(tags=["overlays"])

MAX_TIMELINE_FRAME_BUCKETS = 2000


class TrajectorySample(BaseModel):
    t_ms: int
    bbox: list[float]


class TrackBoxItem(BaseModel):
    id: str
    kind: Literal["face", "object", "appearance"]
    label: str
    entity_id: str | None = None
    start_ms: int
    end_ms: int
    bbox: list[float]
    confidence: float | None = None
    trajectory: list[TrajectorySample] = Field(default_factory=list)


class OcrBoxItem(BaseModel):
    id: str
    text: str
    kind: str = "scene_text"
    start_ms: int
    end_ms: int
    bbox: list[float]
    confidence: float | None = None


class SpeakerSpanItem(BaseModel):
    speaker_cluster_id: str
    display_name: str
    entity_id: str | None = None
    start_ms: int
    end_ms: int
    confidence: float | None = None


class TimestampOverlayFrame(BaseModel):
    t_ms: int
    track_boxes: list[TrackBoxItem] = Field(default_factory=list)
    ocr_boxes: list[OcrBoxItem] = Field(default_factory=list)
    active_speaker: str | None = None
    active_speakers: list[SpeakerSpanItem] = Field(default_factory=list)


class OverlayResponse(BaseModel):
    video_id: UUID
    library_id: UUID
    t_ms: int | None = None
    start_ms: int
    end_ms: int
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    track_boxes: list[TrackBoxItem] = Field(default_factory=list)
    ocr_boxes: list[OcrBoxItem] = Field(default_factory=list)
    speakers: list[SpeakerSpanItem] = Field(default_factory=list)
    active_speaker: str | None = None
    frames: list[TimestampOverlayFrame] = Field(default_factory=list)


class EvidenceLineItem(BaseModel):
    timestamp_ms: int
    end_ms: int
    modality: str
    text: str
    speaker: str | None = None
    bbox: list[float] | None = None


class RelatedMomentItem(BaseModel):
    event_id: UUID
    video_id: UUID
    start_ms: int
    end_ms: int
    link_type: str
    evidence: str = ""
    snippet: str = ""
    thumbnail_url: str | None = None


class EventContextResponse(BaseModel):
    event_id: UUID
    video_id: UUID
    library_id: UUID
    start_ms: int
    end_ms: int
    thumbnail_url: str | None = None
    best_box: list[float] | None = None
    track_boxes: list[TrackBoxItem] = Field(default_factory=list)
    ocr_boxes: list[OcrBoxItem] = Field(default_factory=list)
    evidence_lines: list[EvidenceLineItem] = Field(default_factory=list)
    related_moments: list[RelatedMomentItem] = Field(default_factory=list)


class TranscriptSegmentItem(BaseModel):
    id: UUID
    start_ms: int
    end_ms: int
    text: str
    speaker_label: str | None = None
    confidence: float | None = None


class TimelineEventItem(BaseModel):
    id: UUID
    event_idx: int | None = None
    start_ms: int
    end_ms: int
    is_idle: bool
    combined_text: str = ""
    keyframe_url: str | None = None
    score: float = 0.0


class TimelineSegmentItem(BaseModel):
    id: UUID
    start_ms: int
    end_ms: int
    title: str | None = None
    summary: str = ""


class VideoTimelineResponse(BaseModel):
    video_id: UUID
    library_id: UUID
    title: str | None = None
    duration_ms: int
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    proxy_url: str | None = None
    sprites_vtt_url: str | None = None
    events: list[TimelineEventItem] = Field(default_factory=list)
    transcript_segments: list[TranscriptSegmentItem] = Field(default_factory=list)
    chapters: list[TimelineSegmentItem] = Field(default_factory=list)
    scenes: list[TimelineSegmentItem] = Field(default_factory=list)


def normalize_box(
    raw: Any,
    *,
    width: int | None = None,
    height: int | None = None,
) -> list[float] | None:
    """Convert dict/sequence box into normalized [x1, y1, x2, y2] in [0.0, 1.0]."""
    if raw is None:
        return None
    x1: float
    y1: float
    x2: float
    y2: float

    if isinstance(raw, Mapping):
        if all(k in raw for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = (
                float(raw["x1"]),
                float(raw["y1"]),
                float(raw["x2"]),
                float(raw["y2"]),
            )
        elif all(k in raw for k in ("x", "y", "w", "h")):
            x1 = float(raw["x"])
            y1 = float(raw["y"])
            x2 = x1 + float(raw["w"])
            y2 = y1 + float(raw["h"])
        elif "bbox" in raw:
            return normalize_box(raw["bbox"], width=width, height=height)
        elif "box" in raw:
            return normalize_box(raw["box"], width=width, height=height)
        else:
            return None
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 4:
        x1, y1, x2, y2 = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
    else:
        return None

    if max(abs(x1), abs(x2)) > 1.0001 and width and width > 0:
        x1 /= float(width)
        x2 /= float(width)
    if max(abs(y1), abs(y2)) > 1.0001 and height and height > 0:
        y1 /= float(height)
        y2 /= float(height)

    nx1 = max(0.0, min(1.0, min(x1, x2)))
    ny1 = max(0.0, min(1.0, min(y1, y2)))
    nx2 = max(0.0, min(1.0, max(x1, x2)))
    ny2 = max(0.0, min(1.0, max(y1, y2)))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [round(nx1, 6), round(ny1, 6), round(nx2, 6), round(ny2, 6)]


def _parse_trajectory(
    raw_traj: Sequence[Any] | None,
    *,
    width: int | None,
    height: int | None,
) -> list[TrajectorySample]:
    samples: list[TrajectorySample] = []
    for item in raw_traj or ():
        if not isinstance(item, Mapping):
            continue
        raw_t = (
            item.get("t_ms")
            if item.get("t_ms") is not None
            else item.get("timestamp_ms")
            if item.get("timestamp_ms") is not None
            else item.get("ts_ms")
            if item.get("ts_ms") is not None
            else item.get("time_ms")
        )
        if raw_t is None:
            continue
        box = normalize_box(
            item.get("bbox") or item.get("box") or item,
            width=width,
            height=height,
        )
        if box is None:
            continue
        samples.append(TrajectorySample(t_ms=max(0, int(raw_t)), bbox=box))
    samples.sort(key=lambda s: s.t_ms)
    return samples


def _interpolate_track_box(
    samples: Sequence[TrajectorySample],
    fallback: list[float] | None,
    t_ms: int,
) -> list[float] | None:
    if not samples:
        return fallback
    if len(samples) == 1 or t_ms <= samples[0].t_ms:
        return samples[0].bbox
    if t_ms >= samples[-1].t_ms:
        return samples[-1].bbox

    for i in range(len(samples) - 1):
        a = samples[i]
        b = samples[i + 1]
        if a.t_ms <= t_ms <= b.t_ms:
            dt = b.t_ms - a.t_ms
            if dt <= 0 or dt > 3000:
                return a.bbox if (t_ms - a.t_ms) <= (b.t_ms - t_ms) else b.bbox
            alpha = (t_ms - a.t_ms) / float(dt)
            return [
                round(a.bbox[k] + alpha * (b.bbox[k] - a.bbox[k]), 6)
                for k in range(4)
            ]
    return fallback


async def _load_s1a_ocr_boxes(
    session: AsyncSession,
    object_store: ObjectStore,
    video_id: UUID,
    win_start: int,
    win_end: int,
    *,
    width: int | None,
    height: int | None,
) -> list[OcrBoxItem]:
    chunks = list(
        (
            await session.scalars(
                select(ChunkState)
                .where(
                    ChunkState.video_id == video_id,
                    ChunkState.stage == "s1a_visual",
                    ChunkState.status == "done",
                )
                .order_by(ChunkState.chunk_idx.asc())
            )
        ).all()
    )
    if not chunks:
        return []

    seen: dict[tuple[int, int], OcrBoxItem] = {}
    for ch in chunks:
        key = f"videos/{video_id}/chunks/{ch.chunk_idx}/visual_signals.json"
        try:
            raw = await object_store.get_object(key)
        except FileNotFoundError:
            continue
        payload = json.loads(raw.decode("utf-8"))
        ts_list = payload.get("timestamps_ms") or []
        boxes_list = payload.get("ocr_boxes") or []
        for idx, ts_val in enumerate(ts_list):
            ts_ms = int(ts_val)
            span_end = ts_ms + 1000
            if span_end <= win_start or ts_ms >= win_end:
                continue
            frame_boxes = boxes_list[idx] if idx < len(boxes_list) else ()
            for b_idx, raw_box in enumerate(frame_boxes):
                norm = normalize_box(raw_box, width=width, height=height)
                if norm is None:
                    continue
                seen[(ts_ms, b_idx)] = OcrBoxItem(
                    id=f"s1a:{ch.chunk_idx}:{ts_ms}:{b_idx}",
                    text="",
                    kind="ocr_det",
                    start_ms=ts_ms,
                    end_ms=span_end,
                    bbox=norm,
                    confidence=None,
                )
    return [seen[k] for k in sorted(seen.keys())]


async def _collect_overlays(
    session: AsyncSession,
    object_store: ObjectStore,
    video: Video,
    win_start: int,
    win_end: int,
    *,
    target_t_ms: int | None,
) -> tuple[list[TrackBoxItem], list[OcrBoxItem], list[SpeakerSpanItem]]:
    q_range = ms_range(win_start, max(win_start + 1, win_end))
    width, height = video.width, video.height

    ent_rows = list(
        (
            await session.scalars(
                select(CanonicalEntity).where(CanonicalEntity.library_id == video.library_id)
            )
        ).all()
    )
    ent_name_by_id = {e.entity_id: e.name for e in ent_rows}

    face_rows = list(
        (
            await session.scalars(
                select(FaceTrack)
                .where(FaceTrack.video_id == video.id, FaceTrack.span.overlaps(q_range))
                .order_by(func.lower(FaceTrack.span).asc())
            )
        ).all()
    )
    obj_rows = list(
        (
            await session.scalars(
                select(ObjectTrack)
                .where(ObjectTrack.video_id == video.id, ObjectTrack.span.overlaps(q_range))
                .order_by(func.lower(ObjectTrack.span).asc())
            )
        ).all()
    )
    app_rows = list(
        (
            await session.scalars(
                select(Appearance)
                .where(
                    Appearance.video_id == video.id,
                    Appearance.span.overlaps(q_range),
                    Appearance.bbox.is_not(None),
                )
                .order_by(func.lower(Appearance.span).asc())
            )
        ).all()
    )

    track_boxes: list[TrackBoxItem] = []
    covered_face_ids = {f.id for f in face_rows}
    covered_obj_ids = {o.id for o in obj_rows}

    for ft in face_rows:
        traj = _parse_trajectory(ft.trajectory, width=width, height=height)
        rep = normalize_box(ft.representative_box, width=width, height=height)
        ref_t = target_t_ms if target_t_ms is not None else int(ft.span.lower or 0)
        box = _interpolate_track_box(traj, rep, ref_t)
        if box is None:
            continue
        label = (
            ent_name_by_id.get(ft.canonical_entity_id)
            if ft.canonical_entity_id is not None
            else None
        ) or ft.face_cluster_id or f"face_{ft.track_idx or 0}"
        track_boxes.append(
            TrackBoxItem(
                id=str(ft.id),
                kind="face",
                label=label,
                entity_id=str(ft.canonical_entity_id) if ft.canonical_entity_id else None,
                start_ms=int(ft.span.lower or 0),
                end_ms=int(ft.span.upper or 0),
                bbox=box,
                confidence=ft.confidence,
                trajectory=traj,
            )
        )

    for ot in obj_rows:
        traj = _parse_trajectory(ot.trajectory, width=width, height=height)
        rep = normalize_box(ot.representative_box, width=width, height=height)
        ref_t = target_t_ms if target_t_ms is not None else int(ot.span.lower or 0)
        box = _interpolate_track_box(traj, rep, ref_t)
        if box is None:
            continue
        ent_name = (
            ent_name_by_id.get(ot.canonical_entity_id)
            if ot.canonical_entity_id is not None
            else None
        )
        label = ent_name or ot.label
        track_boxes.append(
            TrackBoxItem(
                id=str(ot.id),
                kind="object",
                label=label,
                entity_id=str(ot.canonical_entity_id) if ot.canonical_entity_id else None,
                start_ms=int(ot.span.lower or 0),
                end_ms=int(ot.span.upper or 0),
                bbox=box,
                confidence=ot.confidence,
                trajectory=traj,
            )
        )

    for app in app_rows:
        if app.face_track_id in covered_face_ids or app.object_track_id in covered_obj_ids:
            continue
        box = normalize_box(app.bbox, width=width, height=height)
        if box is None:
            continue
        track_boxes.append(
            TrackBoxItem(
                id=str(app.id),
                kind="appearance",
                label=ent_name_by_id.get(app.entity_id, "entity"),
                entity_id=str(app.entity_id),
                start_ms=int(app.span.lower or 0),
                end_ms=int(app.span.upper or 0),
                bbox=box,
                confidence=app.confidence,
                trajectory=[],
            )
        )

    ocr_rows = list(
        (
            await session.scalars(
                select(OcrSpan)
                .where(OcrSpan.video_id == video.id, OcrSpan.span.overlaps(q_range))
                .order_by(func.lower(OcrSpan.span).asc())
            )
        ).all()
    )
    ocr_boxes: list[OcrBoxItem] = []
    for ocr in ocr_rows:
        norm = normalize_box(ocr.bbox, width=width, height=height)
        if norm is None:
            continue
        ocr_boxes.append(
            OcrBoxItem(
                id=str(ocr.id),
                text=ocr.text,
                kind=ocr.kind,
                start_ms=int(ocr.span.lower or 0),
                end_ms=int(ocr.span.upper or 0),
                bbox=norm,
                confidence=ocr.confidence,
            )
        )

    if not ocr_boxes:
        ocr_boxes = await _load_s1a_ocr_boxes(
            session, object_store, video.id, win_start, win_end, width=width, height=height
        )

    voice_rows = list(
        (await session.scalars(select(Voice).where(Voice.video_id == video.id))).all()
    )
    voice_by_id = {v.id: v for v in voice_rows}
    voice_by_cluster = {v.speaker_cluster_id: v for v in voice_rows}

    turn_rows = list(
        (
            await session.scalars(
                select(SpeakerTurn)
                .where(SpeakerTurn.video_id == video.id, SpeakerTurn.span.overlaps(q_range))
                .order_by(func.lower(SpeakerTurn.span).asc())
            )
        ).all()
    )
    speakers: list[SpeakerSpanItem] = []
    for turn in turn_rows:
        voice = (
            voice_by_id.get(turn.voice_id)
            if turn.voice_id is not None
            else voice_by_cluster.get(turn.speaker_cluster_id)
        )
        ent_id = voice.canonical_entity_id if voice is not None else None
        display = (
            (ent_name_by_id.get(ent_id) if ent_id is not None else None)
            or (voice.display_name if voice is not None else None)
            or turn.speaker_cluster_id
        )
        speakers.append(
            SpeakerSpanItem(
                speaker_cluster_id=turn.speaker_cluster_id,
                display_name=display,
                entity_id=str(ent_id) if ent_id is not None else None,
                start_ms=int(turn.span.lower or 0),
                end_ms=int(turn.span.upper or 0),
                confidence=turn.confidence,
            )
        )

    if not speakers:
        tr_rows = list(
            (
                await session.scalars(
                    select(TranscriptSegment)
                    .where(
                        TranscriptSegment.video_id == video.id,
                        TranscriptSegment.span.overlaps(q_range),
                        TranscriptSegment.speaker_label.is_not(None),
                    )
                    .order_by(func.lower(TranscriptSegment.span).asc())
                )
            ).all()
        )
        for tr in tr_rows:
            if not tr.speaker_label:
                continue
            speakers.append(
                SpeakerSpanItem(
                    speaker_cluster_id=tr.speaker_label,
                    display_name=tr.speaker_label,
                    entity_id=None,
                    start_ms=int(tr.span.lower or 0),
                    end_ms=int(tr.span.upper or 0),
                    confidence=tr.confidence,
                )
            )

    return track_boxes, ocr_boxes, speakers


def _snapshot_at(
    t_ms: int,
    track_boxes: Sequence[TrackBoxItem],
    ocr_boxes: Sequence[OcrBoxItem],
    speakers: Sequence[SpeakerSpanItem],
) -> TimestampOverlayFrame:
    active_tracks: list[TrackBoxItem] = []
    for tb in track_boxes:
        if tb.start_ms <= t_ms < max(tb.start_ms + 1, tb.end_ms):
            resolved_box = _interpolate_track_box(tb.trajectory, tb.bbox, t_ms) or tb.bbox
            active_tracks.append(
                TrackBoxItem(
                    id=tb.id,
                    kind=tb.kind,
                    label=tb.label,
                    entity_id=tb.entity_id,
                    start_ms=tb.start_ms,
                    end_ms=tb.end_ms,
                    bbox=resolved_box,
                    confidence=tb.confidence,
                    trajectory=tb.trajectory,
                )
            )

    active_ocr = [
        ob for ob in ocr_boxes if ob.start_ms <= t_ms < max(ob.start_ms + 1, ob.end_ms)
    ]
    active_spk = [
        sp for sp in speakers if sp.start_ms <= t_ms < max(sp.start_ms + 1, sp.end_ms)
    ]
    lead_speaker = active_spk[0].display_name if active_spk else None
    return TimestampOverlayFrame(
        t_ms=t_ms,
        track_boxes=active_tracks,
        ocr_boxes=active_ocr,
        active_speaker=lead_speaker,
        active_speakers=active_spk,
    )


@router.get(
    "/libraries/{library_id}/videos/{video_id}/overlays",
    response_model=OverlayResponse,
)
async def get_video_overlays(
    library_id: UUID,
    video_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
    t_ms: Annotated[int | None, Query(ge=0)] = None,
    start_ms: Annotated[int | None, Query(ge=0)] = None,
    end_ms: Annotated[int | None, Query(ge=0)] = None,
    step_ms: Annotated[int, Query(ge=50, le=10000)] = 1000,
) -> OverlayResponse:
    """Return normalized [x1, y1, x2, y2] track boxes, OCR boxes, and active speaker per timestamp."""
    video = await _get_scoped_video(session, library_id, video_id)

    if t_ms is not None and start_ms is None and end_ms is None:
        win_start = t_ms
        win_end = t_ms + 1
    else:
        win_start = start_ms if start_ms is not None else 0
        fallback_end = max(win_start + 1, int(video.duration_ms or 0), 1)
        win_end = end_ms if end_ms is not None else fallback_end
        if win_end < win_start:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="end_ms must be >= start_ms",
            )
        if win_end == win_start:
            win_end = win_start + 1

    track_boxes, ocr_boxes, speakers = await _collect_overlays(
        session,
        object_store,
        video,
        win_start,
        win_end,
        target_t_ms=t_ms,
    )

    if t_ms is not None and start_ms is None and end_ms is None:
        snap = _snapshot_at(t_ms, track_boxes, ocr_boxes, speakers)
        return OverlayResponse(
            video_id=video.id,
            library_id=video.library_id,
            t_ms=t_ms,
            start_ms=win_start,
            end_ms=win_end,
            width=video.width,
            height=video.height,
            fps=video.fps,
            track_boxes=snap.track_boxes,
            ocr_boxes=snap.ocr_boxes,
            speakers=snap.active_speakers,
            active_speaker=snap.active_speaker,
            frames=[snap],
        )

    timestamps_set: set[int] = set()
    cur = win_start
    while cur < win_end and len(timestamps_set) < MAX_TIMELINE_FRAME_BUCKETS:
        timestamps_set.add(cur)
        cur += step_ms
    for tb in track_boxes:
        if win_start <= tb.start_ms < win_end:
            timestamps_set.add(tb.start_ms)
        for s in tb.trajectory:
            if win_start <= s.t_ms < win_end:
                timestamps_set.add(s.t_ms)
    for ob in ocr_boxes:
        if win_start <= ob.start_ms < win_end:
            timestamps_set.add(ob.start_ms)
    for sp in speakers:
        if win_start <= sp.start_ms < win_end:
            timestamps_set.add(sp.start_ms)
    if t_ms is not None:
        timestamps_set.add(t_ms)

    ordered_ts = sorted(timestamps_set)[:MAX_TIMELINE_FRAME_BUCKETS]
    frames = [_snapshot_at(ts, track_boxes, ocr_boxes, speakers) for ts in ordered_ts]

    active_spk: str | None = None
    if t_ms is not None:
        active_spk = _snapshot_at(t_ms, track_boxes, ocr_boxes, speakers).active_speaker
    elif speakers:
        active_spk = speakers[0].display_name

    return OverlayResponse(
        video_id=video.id,
        library_id=video.library_id,
        t_ms=t_ms,
        start_ms=win_start,
        end_ms=win_end,
        width=video.width,
        height=video.height,
        fps=video.fps,
        track_boxes=track_boxes,
        ocr_boxes=ocr_boxes,
        speakers=speakers,
        active_speaker=active_spk,
        frames=frames,
    )


@router.get(
    "/libraries/{library_id}/videos/{video_id}/timeline",
    response_model=VideoTimelineResponse,
)
async def get_video_timeline(
    library_id: UUID,
    video_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> VideoTimelineResponse:
    """Return single-clock video timeline (events, transcript segments, chapters, scenes)."""
    video = await _get_scoped_video(session, library_id, video_id)

    events = list(
        (
            await session.scalars(
                select(Event)
                .where(Event.video_id == video.id)
                .order_by(func.lower(Event.span).asc(), Event.event_idx.asc())
            )
        ).all()
    )
    transcripts = list(
        (
            await session.scalars(
                select(TranscriptSegment)
                .where(TranscriptSegment.video_id == video.id)
                .order_by(func.lower(TranscriptSegment.span).asc(), TranscriptSegment.segment_idx.asc())
            )
        ).all()
    )
    chapters = list(
        (
            await session.scalars(
                select(Chapter)
                .where(Chapter.video_id == video.id)
                .order_by(Chapter.chapter_idx.asc(), func.lower(Chapter.span).asc())
            )
        ).all()
    )
    scenes = list(
        (
            await session.scalars(
                select(Scene)
                .where(Scene.video_id == video.id)
                .order_by(func.lower(Scene.span).asc())
            )
        ).all()
    )

    base = f"/libraries/{library_id}/videos/{video_id}"
    return VideoTimelineResponse(
        video_id=video.id,
        library_id=video.library_id,
        title=video.title,
        duration_ms=int(video.duration_ms),
        fps=video.fps,
        width=video.width,
        height=video.height,
        proxy_url=f"{base}/proxy" if video.proxy_key else None,
        sprites_vtt_url=f"{base}/sprites.vtt" if video.sprites_key else None,
        events=[
            TimelineEventItem(
                id=ev.id,
                event_idx=ev.event_idx,
                start_ms=int(ev.span.lower or 0),
                end_ms=int(ev.span.upper or 0),
                is_idle=ev.is_idle,
                combined_text=ev.combined_text,
                keyframe_url=(
                    f"{base}/events/{ev.id}/keyframe" if ev.keyframe_keys else None
                ),
            )
            for ev in events
        ],
        transcript_segments=[
            TranscriptSegmentItem(
                id=tr.id,
                start_ms=int(tr.span.lower or 0),
                end_ms=int(tr.span.upper or 0),
                text=tr.text,
                speaker_label=tr.speaker_label,
                confidence=tr.confidence,
            )
            for tr in transcripts
        ],
        chapters=[
            TimelineSegmentItem(
                id=ch.id,
                start_ms=int(ch.span.lower or 0),
                end_ms=int(ch.span.upper or 0),
                title=ch.title,
                summary=ch.summary,
            )
            for ch in chapters
        ],
        scenes=[
            TimelineSegmentItem(
                id=sc.id,
                start_ms=int(sc.span.lower or 0),
                end_ms=int(sc.span.upper or 0),
                title=sc.title,
                summary=sc.summary,
            )
            for sc in scenes
        ],
    )


@router.get(
    "/libraries/{library_id}/videos/{video_id}/events/{event_id}/context",
    response_model=EventContextResponse,
)
async def get_event_context(
    library_id: UUID,
    video_id: UUID,
    event_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    object_store: Annotated[ObjectStore, Depends(get_object_store)],
) -> EventContextResponse:
    """Return best box, timed evidence lines, and related moments for an event ResultCard."""
    video = await _get_scoped_video(session, library_id, video_id)
    event = await session.scalar(
        select(Event).where(Event.id == event_id, Event.video_id == video.id)
    )
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event {event_id} not found in video {video_id}",
        )

    ev_start = int(event.span.lower or 0)
    ev_end = max(ev_start + 1, int(event.span.upper or ev_start + 1))
    ev_range = ms_range(ev_start, ev_end)

    track_boxes, ocr_boxes, _speakers = await _collect_overlays(
        session, object_store, video, ev_start, ev_end, target_t_ms=ev_start
    )

    best_box: list[float] | None = None
    if ocr_boxes:
        best_box = ocr_boxes[0].bbox
    elif track_boxes:
        best_box = track_boxes[0].bbox

    evidence_lines: list[EvidenceLineItem] = []

    tr_rows = list(
        (
            await session.scalars(
                select(TranscriptSegment)
                .where(
                    TranscriptSegment.video_id == video.id,
                    TranscriptSegment.span.overlaps(ev_range),
                )
                .order_by(func.lower(TranscriptSegment.span).asc())
            )
        ).all()
    )
    for tr in tr_rows:
        evidence_lines.append(
            EvidenceLineItem(
                timestamp_ms=int(tr.span.lower or 0),
                end_ms=int(tr.span.upper or 0),
                modality="speech",
                text=tr.text,
                speaker=tr.speaker_label,
            )
        )

    for ob in ocr_boxes:
        if ob.text.strip():
            evidence_lines.append(
                EvidenceLineItem(
                    timestamp_ms=ob.start_ms,
                    end_ms=ob.end_ms,
                    modality="ocr",
                    text=ob.text,
                    bbox=ob.bbox,
                )
            )

    eec_rows = list(
        (
            await session.scalars(
                select(EntityEventCaption).where(EntityEventCaption.event_id == event.id)
            )
        ).all()
    )
    for eec in eec_rows:
        eec_box = normalize_box(eec.bbox, width=video.width, height=video.height)
        if best_box is None and eec_box is not None:
            best_box = eec_box
        evidence_lines.append(
            EvidenceLineItem(
                timestamp_ms=ev_start,
                end_ms=ev_end,
                modality="entity",
                text=eec.focused_caption,
                bbox=eec_box,
            )
        )

    if isinstance(event.caption_json, Mapping):
        vis_cap = str(event.caption_json.get("visual_caption") or "").strip()
        if vis_cap:
            evidence_lines.append(
                EvidenceLineItem(
                    timestamp_ms=ev_start,
                    end_ms=ev_end,
                    modality="vision",
                    text=vis_cap,
                )
            )
    elif event.combined_text.strip() and not evidence_lines:
        evidence_lines.append(
            EvidenceLineItem(
                timestamp_ms=ev_start,
                end_ms=ev_end,
                modality="text",
                text=event.combined_text.strip(),
            )
        )

    evidence_lines.sort(key=lambda item: item.timestamp_ms)

    related_moments: list[RelatedMomentItem] = []
    seen_related_ids: set[UUID] = {event.id}

    link_rows = list(
        (
            await session.scalars(
                select(EventLink).where(
                    (EventLink.src_event_id == event.id)
                    | (EventLink.dst_event_id == event.id)
                )
            )
        ).all()
    )
    linked_event_ids = [
        lk.dst_event_id if lk.src_event_id == event.id else lk.src_event_id
        for lk in link_rows
    ]
    if linked_event_ids:
        linked_events = {
            e.id: e
            for e in (
                await session.scalars(select(Event).where(Event.id.in_(linked_event_ids)))
            ).all()
        }
        for lk in link_rows:
            target_id = lk.dst_event_id if lk.src_event_id == event.id else lk.src_event_id
            if target_id in seen_related_ids:
                continue
            target_ev = linked_events.get(target_id)
            if target_ev is None:
                continue
            seen_related_ids.add(target_id)
            related_moments.append(
                RelatedMomentItem(
                    event_id=target_ev.id,
                    video_id=target_ev.video_id,
                    start_ms=int(target_ev.span.lower or 0),
                    end_ms=int(target_ev.span.upper or 0),
                    link_type=lk.link_type,
                    evidence=lk.evidence,
                    snippet=target_ev.combined_text[:180],
                    thumbnail_url=(
                        f"/libraries/{library_id}/videos/{target_ev.video_id}/events/{target_ev.id}/keyframe"
                        if target_ev.keyframe_keys
                        else f"/libraries/{library_id}/videos/{target_ev.video_id}/thumbnail?t_ms={int(target_ev.span.lower or 0)}"
                    ),
                )
            )

    if len(related_moments) < 3:
        neighbor_rows = list(
            (
                await session.scalars(
                    select(Event)
                    .where(
                        Event.video_id == video.id,
                        Event.id != event.id,
                        Event.is_idle.is_(False),
                    )
                    .order_by(func.abs(func.lower(Event.span) - ev_start).asc())
                    .limit(4)
                )
            ).all()
        )
        for nb in neighbor_rows:
            if nb.id in seen_related_ids:
                continue
            seen_related_ids.add(nb.id)
            nb_start = int(nb.span.lower or 0)
            nb_end = int(nb.span.upper or 0)
            rel_kind = "following" if nb_start >= ev_start else "preceding"
            related_moments.append(
                RelatedMomentItem(
                    event_id=nb.id,
                    video_id=nb.video_id,
                    start_ms=nb_start,
                    end_ms=nb_end,
                    link_type=rel_kind,
                    evidence="Adjacent timeline moment",
                    snippet=nb.combined_text[:180],
                    thumbnail_url=(
                        f"/libraries/{library_id}/videos/{nb.video_id}/events/{nb.id}/keyframe"
                        if nb.keyframe_keys
                        else f"/libraries/{library_id}/videos/{nb.video_id}/thumbnail?t_ms={nb_start}"
                    ),
                )
            )
            if len(related_moments) >= 4:
                break

    base = f"/libraries/{library_id}/videos/{video_id}"
    thumb_url = (
        f"{base}/events/{event.id}/keyframe"
        if event.keyframe_keys
        else f"{base}/thumbnail?t_ms={ev_start}"
    )
    return EventContextResponse(
        event_id=event.id,
        video_id=video.id,
        library_id=video.library_id,
        start_ms=ev_start,
        end_ms=ev_end,
        thumbnail_url=thumb_url,
        best_box=best_box,
        track_boxes=track_boxes,
        ocr_boxes=ocr_boxes,
        evidence_lines=evidence_lines,
        related_moments=related_moments,
    )


__all__ = [
    "EventContextResponse",
    "EvidenceLineItem",
    "OcrBoxItem",
    "OverlayResponse",
    "RelatedMomentItem",
    "SpeakerSpanItem",
    "TimelineEventItem",
    "TimelineSegmentItem",
    "TimestampOverlayFrame",
    "TrackBoxItem",
    "TrajectorySample",
    "TranscriptSegmentItem",
    "VideoTimelineResponse",
    "get_event_context",
    "get_video_overlays",
    "get_video_timeline",
    "normalize_box",
    "router",
]
