from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.api.routes.ingest import get_db_session
from packages.core.auth import record_audit_log
from packages.core.db.models import (
    AuditLog,
    CanonicalEntity,
    ChunkState,
    Event,
    FaceTrack,
    Library,
    SpeakerTurn,
    Video,
    Voice,
)

router = APIRouter(tags=["admin"])


class CreateLibraryRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    face_id_enabled: bool = False


class UpdateLibraryRequest(BaseModel):
    face_id_enabled: bool | None = None
    name: str | None = None


class RenameClusterRequest(BaseModel):
    cluster_id: str
    new_name: str = Field(min_length=1, max_length=255)
    video_id: UUID | None = None


class MergeClustersRequest(BaseModel):
    source_cluster_id: str
    target_cluster_id: str
    video_id: UUID | None = None


@router.post("/libraries", status_code=status.HTTP_201_CREATED)
async def create_library(
    body: CreateLibraryRequest,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    existing = await session.scalar(select(Library).where(Library.name == body.name.strip()))
    if existing is not None:
        return {
            "id": str(existing.id),
            "name": existing.name,
            "face_id_enabled": existing.face_id_enabled,
        }
    lib = Library(
        name=body.name.strip(),
        model_manifest=request.app.state.manifest.model_dump()
        if getattr(request.app.state, "manifest", None) is not None
        else {},
        face_id_enabled=body.face_id_enabled,
    )
    session.add(lib)
    await session.commit()
    return {
        "id": str(lib.id),
        "name": lib.name,
        "face_id_enabled": lib.face_id_enabled,
    }


@router.patch("/libraries/{library_id}")
async def update_library(
    library_id: UUID,
    body: UpdateLibraryRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")
    if body.face_id_enabled is not None:
        lib.face_id_enabled = body.face_id_enabled
    if body.name is not None and body.name.strip():
        lib.name = body.name.strip()
    await session.commit()
    return {
        "id": str(lib.id),
        "name": lib.name,
        "face_id_enabled": lib.face_id_enabled,
    }


@router.get("/libraries/{library_id}/stats")
async def get_library_stats(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")

    videos_count = int(
        await session.scalar(select(func.count(Video.id)).where(Video.library_id == library_id)) or 0
    )
    events_count = int(
        await session.scalar(
            select(func.count(Event.id))
            .join(Video, Event.video_id == Video.id)
            .where(Video.library_id == library_id, Event.is_idle.is_(False))
        )
        or 0
    )
    faces_count = int(
        await session.scalar(
            select(func.count(FaceTrack.id))
            .join(Video, FaceTrack.video_id == Video.id)
            .where(Video.library_id == library_id)
        )
        or 0
    )
    voices_count = int(
        await session.scalar(
            select(func.count(Voice.id))
            .join(Video, Voice.video_id == Video.id)
            .where(Video.library_id == library_id)
        )
        or 0
    )
    entities_count = int(
        await session.scalar(
            select(func.count(CanonicalEntity.entity_id)).where(
                CanonicalEntity.library_id == library_id
            )
        )
        or 0
    )
    chunk_rows = list(
        (
            await session.execute(
                select(ChunkState.status, func.count(ChunkState.id))
                .join(Video, ChunkState.video_id == Video.id)
                .where(Video.library_id == library_id)
                .group_by(ChunkState.status)
            )
        ).all()
    )
    job_counts = {str(st): int(cnt) for st, cnt in chunk_rows}
    return {
        "library_id": str(library_id),
        "videos": videos_count,
        "events": events_count,
        "faces": faces_count,
        "voices": voices_count,
        "entities": entities_count,
        "jobs": {
            "pending": job_counts.get("pending", 0),
            "running": job_counts.get("running", 0),
            "done": job_counts.get("done", 0),
            "failed": job_counts.get("failed", 0),
        },
    }


@router.get("/libraries/{library_id}/jobs")
async def get_library_jobs(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")

    rows = list(
        (
            await session.execute(
                select(ChunkState, Video.title)
                .join(Video, ChunkState.video_id == Video.id)
                .where(Video.library_id == library_id)
                .order_by(ChunkState.updated_at.desc())
                .limit(100)
            )
        ).all()
    )
    return {
        "jobs": [
            {
                "id": str(c.id),
                "video_id": str(c.video_id),
                "video_title": title or str(c.video_id),
                "chunk_idx": c.chunk_idx,
                "stage": c.stage,
                "status": c.status,
                "start_ms": c.start_ms,
                "end_ms": c.end_ms,
                "retries": c.retries,
                "error": c.error,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
            }
            for c, title in rows
        ]
    }


@router.get("/libraries/{library_id}/faces")
async def list_library_faces(
    library_id: UUID,
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")

    rows = list(
        (
            await session.execute(
                select(FaceTrack, Video.title, CanonicalEntity.name)
                .join(Video, FaceTrack.video_id == Video.id)
                .outerjoin(
                    CanonicalEntity,
                    FaceTrack.canonical_entity_id == CanonicalEntity.entity_id,
                )
                .where(Video.library_id == library_id)
                .order_by(func.lower(FaceTrack.span).asc())
            )
        ).all()
    )

    clusters: dict[str, dict[str, Any]] = {}
    unresolved: list[dict[str, Any]] = []
    named: list[dict[str, Any]] = []

    for ft, vtitle, ent_name in rows:
        cid = ft.face_cluster_id or f"track_{ft.track_idx or ft.id}"
        item = {
            "id": str(ft.id),
            "video_id": str(ft.video_id),
            "video_title": vtitle or str(ft.video_id),
            "cluster_id": cid,
            "name": ent_name,
            "start_ms": int(ft.span.lower or 0),
            "end_ms": int(ft.span.upper or 0),
            "confidence": ft.confidence,
            "bbox": ft.representative_box,
        }
        if ent_name:
            named.append(item)
        else:
            unresolved.append(item)

        cl = clusters.setdefault(
            cid,
            {"cluster_id": cid, "name": ent_name, "track_count": 0, "tracks": []},
        )
        if ent_name and not cl["name"]:
            cl["name"] = ent_name
        cl["track_count"] += 1
        cl["tracks"].append(item)

    principal = getattr(request.state, "principal", None)
    await record_audit_log(
        session,
        library_id=library_id,
        actor_id=principal.subject if principal else "anonymous",
        action="face_cluster_list",
        resource_type="face_tracks",
        client_ip=request.client.host if request.client else None,
        metadata={"cluster_count": len(clusters)},
    )
    await session.commit()

    return {
        "face_id_enabled": lib.face_id_enabled,
        "unresolved": unresolved,
        "named": named,
        "clusters": list(clusters.values()),
    }


@router.get("/libraries/{library_id}/audit-logs")
async def list_audit_logs(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: int = 100,
) -> dict[str, Any]:
    """Return recent multi-tenant audit log entries for a library."""
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")
    rows = list(
        (
            await session.scalars(
                select(AuditLog)
                .where(AuditLog.library_id == library_id)
                .order_by(AuditLog.created_at.desc())
                .limit(min(500, max(1, limit)))
            )
        ).all()
    )
    return {
        "logs": [
            {
                "id": str(row.id),
                "library_id": str(row.library_id) if row.library_id else None,
                "actor_id": row.actor_id,
                "action": row.action,
                "resource_type": row.resource_type,
                "resource_id": row.resource_id,
                "query_text": row.query_text,
                "client_ip": row.client_ip,
                "metadata": row.metadata_json,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]
    }


@router.post("/libraries/{library_id}/faces/rename")
async def rename_face_cluster(
    library_id: UUID,
    body: RenameClusterRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")

    ent = await session.scalar(
        select(CanonicalEntity).where(
            CanonicalEntity.library_id == library_id,
            CanonicalEntity.face_cluster_id == body.cluster_id,
        )
    )
    if ent is None:
        ent = CanonicalEntity(
            library_id=library_id,
            video_id=body.video_id,
            name=body.new_name.strip(),
            entity_type="person",
            face_cluster_id=body.cluster_id,
            summary=f"Named face cluster {body.cluster_id}",
        )
        session.add(ent)
        await session.flush()
    else:
        ent.name = body.new_name.strip()

    vid_subq = select(Video.id).where(Video.library_id == library_id)
    await session.execute(
        update(FaceTrack)
        .where(
            FaceTrack.video_id.in_(vid_subq),
            FaceTrack.face_cluster_id == body.cluster_id,
        )
        .values(canonical_entity_id=ent.entity_id)
    )
    await session.commit()
    return {"entity_id": str(ent.entity_id), "name": ent.name, "cluster_id": body.cluster_id}


@router.post("/libraries/{library_id}/faces/merge")
async def merge_face_clusters(
    library_id: UUID,
    body: MergeClustersRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    vid_subq = select(Video.id).where(Video.library_id == library_id)
    target_ent = await session.scalar(
        select(CanonicalEntity).where(
            CanonicalEntity.library_id == library_id,
            CanonicalEntity.face_cluster_id == body.target_cluster_id,
        )
    )
    await session.execute(
        update(FaceTrack)
        .where(
            FaceTrack.video_id.in_(vid_subq),
            FaceTrack.face_cluster_id == body.source_cluster_id,
        )
        .values(
            face_cluster_id=body.target_cluster_id,
            canonical_entity_id=target_ent.entity_id if target_ent else None,
        )
    )
    await session.commit()
    return {"merged_into": body.target_cluster_id}


@router.get("/libraries/{library_id}/voices")
async def list_library_voices(
    library_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    lib = await session.get(Library, library_id)
    if lib is None:
        raise HTTPException(status_code=404, detail=f"Library {library_id} not found")

    voice_rows = list(
        (
            await session.execute(
                select(Voice, Video.title)
                .join(Video, Voice.video_id == Video.id)
                .where(Video.library_id == library_id)
                .order_by(func.lower(Voice.span).asc())
            )
        ).all()
    )
    turn_rows = list(
        (
            await session.execute(
                select(SpeakerTurn, Video.title)
                .join(Video, SpeakerTurn.video_id == Video.id)
                .where(Video.library_id == library_id)
                .order_by(func.lower(SpeakerTurn.span).asc())
                .limit(250)
            )
        ).all()
    )

    display_map: dict[str, str] = {}
    for v, _ in voice_rows:
        if v.display_name:
            display_map[v.speaker_cluster_id] = v.display_name

    clusters: dict[str, dict[str, Any]] = {}
    segments: list[dict[str, Any]] = []
    for st, vtitle in turn_rows:
        cid = st.speaker_cluster_id
        dname = display_map.get(cid)
        start_ms = int(st.span.lower or 0)
        end_ms = int(st.span.upper or 0)
        item = {
            "id": str(st.id),
            "video_id": str(st.video_id),
            "video_title": vtitle or str(st.video_id),
            "speaker_cluster_id": cid,
            "display_name": dname,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "confidence": st.confidence,
        }
        segments.append(item)
        cl = clusters.setdefault(
            cid,
            {"cluster_id": cid, "display_name": dname, "segment_count": 0, "total_ms": 0},
        )
        cl["segment_count"] += 1
        cl["total_ms"] += max(0, end_ms - start_ms)

    for v, vtitle in voice_rows:
        if v.speaker_cluster_id not in clusters:
            clusters[v.speaker_cluster_id] = {
                "cluster_id": v.speaker_cluster_id,
                "display_name": v.display_name,
                "segment_count": 1,
                "total_ms": max(0, int(v.span.upper or 0) - int(v.span.lower or 0)),
                "video_title": vtitle,
            }

    return {
        "clusters": list(clusters.values()),
        "segments": segments,
    }


@router.post("/libraries/{library_id}/voices/rename")
async def rename_voice_cluster(
    library_id: UUID,
    body: RenameClusterRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    vid_subq = select(Video.id).where(Video.library_id == library_id)
    await session.execute(
        update(Voice)
        .where(Voice.video_id.in_(vid_subq), Voice.speaker_cluster_id == body.cluster_id)
        .values(display_name=body.new_name.strip())
    )
    await session.execute(
        update(CanonicalEntity)
        .where(
            CanonicalEntity.library_id == library_id,
            CanonicalEntity.speaker_cluster_id == body.cluster_id,
        )
        .values(name=body.new_name.strip())
    )
    await session.commit()
    return {"cluster_id": body.cluster_id, "display_name": body.new_name.strip()}


@router.post("/libraries/{library_id}/voices/merge")
async def merge_voice_clusters(
    library_id: UUID,
    body: MergeClustersRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> dict[str, Any]:
    vid_subq = select(Video.id).where(Video.library_id == library_id)
    await session.execute(
        update(SpeakerTurn)
        .where(
            SpeakerTurn.video_id.in_(vid_subq),
            SpeakerTurn.speaker_cluster_id == body.source_cluster_id,
        )
        .values(speaker_cluster_id=body.target_cluster_id)
    )
    await session.execute(
        update(Voice)
        .where(Voice.video_id.in_(vid_subq), Voice.speaker_cluster_id == body.source_cluster_id)
        .values(speaker_cluster_id=body.target_cluster_id)
    )
    await session.commit()
    return {"merged_into": body.target_cluster_id}


@router.get("/system/info")
async def get_system_info(request: Request) -> dict[str, Any]:
    cfg = request.app.state.settings
    manifest = request.app.state.manifest
    return {
        "profile_path": str(cfg.profile_path),
        "storage_backend": cfg.storage_backend,
        "qdrant_url": cfg.qdrant_url,
        "manifest": manifest.model_dump() if manifest is not None else {},
        "profile_data": cfg.profile_data,
    }


__all__ = ["router"]
