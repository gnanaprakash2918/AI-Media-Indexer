from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from apps.worker.adapters.vllm import (
    SpeakerDescription,
    VLLMVLMAdapter,
    VLMCaptionPayload,
    VLMCaptionResult,
)
from apps.worker.stages._common import (
    cosine_similarity,
    load_stitched_visual_signals,
    mean_unit_vector,
    segment_frame_indices,
    spans_overlap,
)
from apps.worker.stages.s0_proxy import CHUNK_OVERLAP_MS, StageObjectStore
from packages.core.config import Settings
from packages.core.db.models import (
    ChunkState,
    Event,
    ModelRun,
    SpeakerTurn,
    TranscriptSegment,
    Video,
)

logger = logging.getLogger(__name__)

DEFAULT_NEIGHBOR_COSINE_THRESHOLD = 0.97
MAX_EVENT_KEYFRAMES = 4


@dataclass(frozen=True, slots=True)
class Stage4Result:
    """Summary metrics from running Stage 4 batched speaker-aware VLM captions."""

    video_id: UUID
    total_events: int
    active_events: int
    idle_events: int
    vlm_calls: int
    reused_captions: int
    duration_ms: int
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class EventPromptContext:
    """Per-event multimodal inputs assembled from DB prior to VLM prompting."""

    event_id: UUID
    event_idx: int
    start_ms: int
    end_ms: int
    speaker_turns: list[tuple[int, int, str]]
    active_speaker_ids: list[str]
    transcript_text: str


def format_ms_timestamp(ms: int) -> str:
    """Format millisecond offset as HH:MM:SS.mmm."""
    total_ms = max(0, int(ms))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def collect_event_speaker_turns(
    event_start_ms: int,
    event_end_ms: int,
    speaker_turns: Sequence[tuple[int, int, str]],
    transcript_speakers: Sequence[tuple[int, int, str | None]] = (),
) -> tuple[list[tuple[int, int, str]], list[str]]:
    """Return overlapping speaker turns (clipped to event) and ordered unique speaker IDs."""
    overlapping: list[tuple[int, int, str]] = []
    seen: dict[str, None] = {}

    for t_start, t_end, spk_id in speaker_turns:
        if not spk_id:
            continue
        if spans_overlap(event_start_ms, event_end_ms, t_start, t_end):
            clipped_s = max(event_start_ms, t_start)
            clipped_e = min(event_end_ms, t_end)
            overlapping.append((clipped_s, clipped_e, spk_id))
            seen.setdefault(spk_id, None)

    if not overlapping and transcript_speakers:
        for s_start, s_end, spk_label in transcript_speakers:
            if not spk_label:
                continue
            if spans_overlap(event_start_ms, event_end_ms, s_start, s_end):
                clipped_s = max(event_start_ms, s_start)
                clipped_e = min(event_end_ms, s_end)
                overlapping.append((clipped_s, clipped_e, spk_label))
                seen.setdefault(spk_label, None)

    return overlapping, list(seen.keys())


def collect_event_transcript(
    event_start_ms: int,
    event_end_ms: int,
    transcript_segments: Sequence[tuple[int, int, str]],
) -> str:
    """Concatenate transcript text overlapping [event_start_ms, event_end_ms)."""
    parts = [
        text.strip()
        for s_start, s_end, text in transcript_segments
        if text and text.strip() and spans_overlap(event_start_ms, event_end_ms, s_start, s_end)
    ]
    return " ".join(parts)


def build_event_caption_prompt(
    *,
    start_ms: int,
    end_ms: int,
    speaker_turns: Sequence[tuple[int, int, str]],
    active_speaker_ids: Sequence[str],
    transcript_text: str,
) -> str:
    """Build HAVEN §3.2.2 speaker-aware event captioning prompt for Qwen3-VL."""
    by_speaker: dict[str, list[str]] = {spk: [] for spk in active_speaker_ids}
    for s_ms, e_ms, spk in speaker_turns:
        by_speaker.setdefault(spk, []).append(
            f"[{format_ms_timestamp(s_ms)}-{format_ms_timestamp(e_ms)}]"
        )

    if active_speaker_ids:
        speaker_lines = [
            f"- {spk}: turns {', '.join(by_speaker.get(spk) or ['active'])}"
            for spk in active_speaker_ids
        ]
        speaker_block = "\n".join(speaker_lines)
        required_speakers = ", ".join(active_speaker_ids)
    else:
        speaker_block = "- none"
        required_speakers = "none"

    transcript_block = transcript_text.strip() if transcript_text.strip() else "(none)"

    return (
        f"Event window: {format_ms_timestamp(start_ms)} to {format_ms_timestamp(end_ms)}\n"
        f"Overlapping diarized speaker turns (P_i):\n{speaker_block}\n"
        f"Active speaker IDs to bind: {required_speakers}\n"
        f"Transcript (T_i): {transcript_block}\n\n"
        "Task:\n"
        "1. visual_caption (V_i): Describe the visual scene, setting, visible objects, "
        "on-screen text, and actions across the chronological keyframes.\n"
        "2. speaker_descriptions (P'_i): For EVERY active speaker ID listed above, emit an entry "
        "binding that exact speaker_id verbatim to their visual appearance/traits "
        "(clothing, hair, accessories, screen position; or note 'off-screen / not visible' if "
        "unseen) and visible actions, plus a concise combined description sentence.\n"
        "3. entities: List key people, objects, or named entities observed.\n"
        "4. actions: List key actions occurring during this event."
    )


def compute_event_mean_vectors(
    events: Sequence[Event],
    timestamps_ms: Sequence[int],
    vectors: np.ndarray,
) -> list[np.ndarray | None]:
    """Compute L2-normalized mean SigLIP vector for each event span."""
    if not events or vectors.size == 0 or not timestamps_ms:
        return [None] * len(events)

    ts_arr = np.asarray(timestamps_ms, dtype=np.int64)
    f32 = vectors.astype(np.float32)
    norms = np.maximum(np.linalg.norm(f32, axis=1, keepdims=True), 1e-12)
    unit_vecs = (f32 / norms).astype(np.float32)

    out: list[np.ndarray | None] = []
    for ev in events:
        s_ms = int(ev.span.lower or 0)
        e_ms = int(ev.span.upper or 0)
        idx = segment_frame_indices(ts_arr, s_ms, e_ms)
        if idx.size == 0:
            out.append(None)
            continue
        vec = mean_unit_vector(unit_vecs, idx)
        if float(np.linalg.norm(vec)) <= 1e-12:
            out.append(None)
        else:
            out.append(vec)
    return out


def should_reuse_neighbor_caption(
    prev_vec: np.ndarray | None,
    prev_speakers: Sequence[str],
    curr_vec: np.ndarray | None,
    curr_speakers: Sequence[str],
    *,
    anchor_vec: np.ndarray | None = None,
    threshold: float = DEFAULT_NEIGHBOR_COSINE_THRESHOLD,
) -> bool:
    """Return True iff neighbor mean SigLIP cosine >= threshold with identical active speakers."""
    if prev_vec is None or curr_vec is None:
        return False
    if set(prev_speakers) != set(curr_speakers):
        return False
    if cosine_similarity(prev_vec, curr_vec) < threshold:
        return False
    return not (anchor_vec is not None and cosine_similarity(anchor_vec, curr_vec) < threshold)


def normalize_caption_payload(
    payload: VLMCaptionPayload,
    active_speaker_ids: Sequence[str],
    *,
    transcript_text: str = "",
) -> VLMCaptionPayload:
    """Ensure every active speaker ID appears bound to visual traits in speaker_descriptions."""
    by_exact: dict[str, SpeakerDescription] = {}
    by_lower: dict[str, SpeakerDescription] = {}
    for entry in payload.speaker_descriptions:
        sid = entry.speaker_id.strip()
        if not sid:
            continue
        by_exact[sid] = entry
        by_lower.setdefault(sid.lower(), entry)

    normalized_speakers: list[SpeakerDescription] = []
    seen_ids: set[str] = set()

    def _clean_entry(target_id: str, entry: SpeakerDescription) -> SpeakerDescription:
        traits = entry.visual_traits.strip()
        actions = entry.actions.strip()
        desc = entry.description.strip()

        if not traits:
            traits = desc or (
                f"speaker visible or active during: {payload.visual_caption[:120]}".strip()
                if payload.visual_caption.strip()
                else "active speaker in scene"
            )
        if not desc:
            action_part = f"; {actions}" if actions else ""
            desc = f"{target_id} ({traits}{action_part})"
        elif target_id not in desc:
            desc = f"{target_id}: {desc}"
        if traits not in desc:
            desc = f"{desc} [{traits}]"

        return SpeakerDescription(
            speaker_id=target_id,
            visual_traits=traits,
            actions=actions,
            description=desc,
        )

    for spk_id in active_speaker_ids:
        seen_ids.add(spk_id)
        match = by_exact.get(spk_id) or by_lower.get(spk_id.lower())
        if match is not None:
            normalized_speakers.append(_clean_entry(spk_id, match))
        else:
            context_hint = payload.visual_caption.strip() or transcript_text.strip()
            fallback_traits = (
                f"speaker present in scene ({context_hint[:120]})"
                if context_hint
                else "speaker active in audio during event keyframes"
            )
            fallback_actions = ", ".join(payload.actions[:2]) if payload.actions else "speaking"
            normalized_speakers.append(
                SpeakerDescription(
                    speaker_id=spk_id,
                    visual_traits=fallback_traits,
                    actions=fallback_actions,
                    description=f"{spk_id} ({fallback_traits}; {fallback_actions})",
                )
            )

    for entry in payload.speaker_descriptions:
        sid = entry.speaker_id.strip()
        if sid and sid not in seen_ids and sid.lower() not in {s.lower() for s in seen_ids}:
            seen_ids.add(sid)
            normalized_speakers.append(_clean_entry(sid, entry))

    return VLMCaptionPayload(
        visual_caption=payload.visual_caption.strip(),
        speaker_descriptions=normalized_speakers,
        entities=[e.strip() for e in payload.entities if e.strip()],
        actions=[a.strip() for a in payload.actions if a.strip()],
    )


def format_speaker_descriptions_text(
    speaker_descriptions: Sequence[SpeakerDescription],
) -> str:
    """Format speaker_descriptions (P'_i) into text binding each speaker_id to visual traits."""
    clauses: list[str] = []
    for sd in speaker_descriptions:
        sid = sd.speaker_id.strip()
        traits = sd.visual_traits.strip()
        actions = sd.actions.strip()
        desc = sd.description.strip()

        if desc and sid in desc and (not traits or traits in desc):
            clause = desc
        else:
            parts = [p for p in (traits, actions, desc) if p]
            clause = f"{sid}: {'; '.join(parts)}" if parts else sid
        clauses.append(clause)
    return "; ".join(clauses)


def build_combined_text(
    speaker_descriptions_text: str,
    transcript_text: str,
    visual_caption: str,
) -> str:
    """Build events.combined_text = [P'_i; T_i; V_i] in canonical order."""
    sections = [
        part.strip()
        for part in (speaker_descriptions_text, transcript_text, visual_caption)
        if part and part.strip()
    ]
    return "\n".join(sections)


async def run_stage4_vlm_captions(
    session: AsyncSession,
    object_store: StageObjectStore,
    video_id: UUID,
    *,
    vlm_adapter: VLLMVLMAdapter | None = None,
    settings: Settings | None = None,
    overlap_ms: int = CHUNK_OVERLAP_MS,
    reuse_cosine_threshold: float = DEFAULT_NEIGHBOR_COSINE_THRESHOLD,
) -> Stage4Result:
    """Execute Stage 4 batched speaker-aware VLM captioning for all active events of a video."""
    t_start = time.perf_counter()
    video = await session.get(Video, video_id)
    if video is None:
        raise LookupError(f"Video {video_id} not found")

    events = list(
        (
            await session.scalars(
                select(Event)
                .where(Event.video_id == video_id)
                .order_by(Event.event_idx.asc(), func.lower(Event.span).asc())
            )
        ).all()
    )

    if not events:
        elapsed_ms = max(0, round((time.perf_counter() - t_start) * 1000))
        return Stage4Result(
            video_id=video_id,
            total_events=0,
            active_events=0,
            idle_events=0,
            vlm_calls=0,
            reused_captions=0,
            duration_ms=elapsed_ms,
            input_tokens=0,
            output_tokens=0,
        )

    s1a_chunks = list(
        (
            await session.scalars(
                select(ChunkState).where(
                    ChunkState.video_id == video_id,
                    ChunkState.stage == "s1a_visual",
                    ChunkState.status == "done",
                )
            )
        ).all()
    )
    if s1a_chunks:
        timestamps_ms, vectors, _, _ = await load_stitched_visual_signals(
            object_store, video_id, s1a_chunks, video.duration_ms, overlap_ms
        )
        mean_vectors = compute_event_mean_vectors(events, timestamps_ms, vectors)
    else:
        mean_vectors = [None] * len(events)

    db_turns = list(
        (
            await session.scalars(
                select(SpeakerTurn)
                .where(SpeakerTurn.video_id == video_id)
                .order_by(func.lower(SpeakerTurn.span).asc(), func.upper(SpeakerTurn.span).asc())
            )
        ).all()
    )
    speaker_turns = [
        (int(t.span.lower or 0), int(t.span.upper or 0), t.speaker_cluster_id)
        for t in db_turns
    ]

    db_transcripts = list(
        (
            await session.scalars(
                select(TranscriptSegment)
                .where(TranscriptSegment.video_id == video_id)
                .order_by(
                    func.lower(TranscriptSegment.span).asc(),
                    TranscriptSegment.segment_idx.asc(),
                )
            )
        ).all()
    )
    transcript_spans = [
        (int(tr.span.lower or 0), int(tr.span.upper or 0), tr.text)
        for tr in db_transcripts
    ]
    transcript_speakers = [
        (int(tr.span.lower or 0), int(tr.span.upper or 0), tr.speaker_label)
        for tr in db_transcripts
    ]

    contexts: list[EventPromptContext] = []
    reuse_anchor_idx: list[int | None] = [None] * len(events)
    vlm_target_indices: list[int] = []

    idle_count = 0
    active_count = 0
    reused_count = 0

    prev_active_idx: int | None = None
    curr_anchor_idx: int | None = None

    for idx, ev in enumerate(events):
        s_ms = int(ev.span.lower or 0)
        e_ms = int(ev.span.upper or 0)
        ev_turns, active_speakers = collect_event_speaker_turns(
            s_ms, e_ms, speaker_turns, transcript_speakers
        )
        t_text = collect_event_transcript(s_ms, e_ms, transcript_spans)
        ctx = EventPromptContext(
            event_id=ev.id,
            event_idx=ev.event_idx if ev.event_idx is not None else idx,
            start_ms=s_ms,
            end_ms=e_ms,
            speaker_turns=ev_turns,
            active_speaker_ids=active_speakers,
            transcript_text=t_text,
        )
        contexts.append(ctx)

        if ev.is_idle:
            idle_count += 1
            prev_active_idx = None
            curr_anchor_idx = None
            continue

        active_count += 1
        if (
            prev_active_idx is not None
            and prev_active_idx == idx - 1
            and curr_anchor_idx is not None
            and should_reuse_neighbor_caption(
                mean_vectors[prev_active_idx],
                contexts[prev_active_idx].active_speaker_ids,
                mean_vectors[idx],
                active_speakers,
                anchor_vec=mean_vectors[curr_anchor_idx],
                threshold=reuse_cosine_threshold,
            )
        ):
            reuse_anchor_idx[idx] = curr_anchor_idx
            reused_count += 1
        else:
            vlm_target_indices.append(idx)
            curr_anchor_idx = idx
        prev_active_idx = idx

    owned_adapter = vlm_adapter is None
    adapter = vlm_adapter or VLLMVLMAdapter.from_settings(settings)

    total_input_tokens = 0
    total_output_tokens = 0
    results_by_idx: dict[int, VLMCaptionPayload] = {}

    try:
        if vlm_target_indices:
            fetch_sem = asyncio.Semaphore(max(8, min(32, adapter.max_concurrency * 2)))

            async def _caption_event_at(ev_pos: int) -> tuple[int, VLMCaptionResult]:
                ev = events[ev_pos]
                ctx = contexts[ev_pos]
                kf_keys = list(ev.keyframe_keys or [])[:MAX_EVENT_KEYFRAMES]

                async with fetch_sem:
                    frames = list(
                        await asyncio.gather(
                            *(object_store.get_object(key) for key in kf_keys)
                        )
                    )

                prompt = build_event_caption_prompt(
                    start_ms=ctx.start_ms,
                    end_ms=ctx.end_ms,
                    speaker_turns=ctx.speaker_turns,
                    active_speaker_ids=ctx.active_speaker_ids,
                    transcript_text=ctx.transcript_text,
                )
                res = await adapter.caption_structured(frames, prompt)
                return ev_pos, res

            completed = await asyncio.gather(
                *(_caption_event_at(pos) for pos in vlm_target_indices)
            )
            for ev_pos, res in completed:
                ctx = contexts[ev_pos]
                normalized = normalize_caption_payload(
                    res.payload,
                    ctx.active_speaker_ids,
                    transcript_text=ctx.transcript_text,
                )
                results_by_idx[ev_pos] = normalized
                total_input_tokens += res.input_tokens or 0
                total_output_tokens += res.output_tokens or 0
    finally:
        if owned_adapter:
            await adapter.aclose()

    for idx, ev in enumerate(events):
        if ev.is_idle:
            continue
        ctx = contexts[idx]
        anchor = reuse_anchor_idx[idx]
        if anchor is not None:
            payload = normalize_caption_payload(
                results_by_idx[anchor],
                ctx.active_speaker_ids,
                transcript_text=ctx.transcript_text,
            )
        else:
            payload = results_by_idx[idx]

        p_prime = format_speaker_descriptions_text(payload.speaker_descriptions)
        ev.caption_json = payload.model_dump()
        ev.combined_text = build_combined_text(
            p_prime,
            ctx.transcript_text,
            payload.visual_caption,
        )

    elapsed_ms = max(0, round((time.perf_counter() - t_start) * 1000))

    session.add(
        ModelRun(
            library_id=video.library_id,
            video_id=video.id,
            chunk_idx=0,
            stage="s4_vlm",
            model_name=adapter.model_name,
            status="success",
            duration_ms=elapsed_ms,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            params={
                "max_concurrency": adapter.max_concurrency,
                "reuse_cosine_threshold": reuse_cosine_threshold,
            },
            metrics={
                "total_events": len(events),
                "active_events": active_count,
                "idle_events": idle_count,
                "vlm_calls": len(vlm_target_indices),
                "reused_captions": reused_count,
            },
        )
    )

    await session.execute(
        update(Video).where(Video.id == video_id).values(status="captioned")
    )
    await session.flush()

    return Stage4Result(
        video_id=video_id,
        total_events=len(events),
        active_events=active_count,
        idle_events=idle_count,
        vlm_calls=len(vlm_target_indices),
        reused_captions=reused_count,
        duration_ms=elapsed_ms,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
    )


__all__ = [
    "DEFAULT_NEIGHBOR_COSINE_THRESHOLD",
    "MAX_EVENT_KEYFRAMES",
    "EventPromptContext",
    "Stage4Result",
    "build_combined_text",
    "build_event_caption_prompt",
    "collect_event_speaker_turns",
    "collect_event_transcript",
    "compute_event_mean_vectors",
    "format_ms_timestamp",
    "format_speaker_descriptions_text",
    "normalize_caption_payload",
    "run_stage4_vlm_captions",
    "should_reuse_neighbor_caption",
]
