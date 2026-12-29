"""Public catalog, collected search and server-sent event payloads."""

from typing import Annotated, Literal, NotRequired, TypedDict
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, RootModel, TypeAdapter

from indexer.domain.types import Contract, Uncertainty
from indexer.search import explain


class Segment(TypedDict):
    at: int
    label: str


class TrackContext(TypedDict):
    kind: Literal["face", "voice", "sound"]
    label: str
    start_ms: int
    end_ms: int


class AgentHit(TypedDict):
    reference: int
    explanation: explain.Explanation
    video_id: UUID
    title: str
    start_ms: int
    end_ms: int
    channel: str
    clip_start_ms: NotRequired[int]
    match_end_ms: NotRequired[int]
    frame_ms: NotRequired[int]
    score: NotRequired[float]
    excerpt: NotRequired[str]
    label: NotRequired[str]
    track_id: NotRequired[UUID]
    group_id: NotRequired[UUID]
    original: NotRequired[str]
    cue_id: NotRequired[UUID]
    version: NotRequired[int]
    source: NotRequired[str]
    language: NotRequired[str | None]
    first: NotRequired[Segment]
    then: NotRequired[Segment]
    tracks: NotRequired[list[TrackContext]]
    more_tracks: NotRequired[bool]


class AgentStep(TypedDict):
    tool: Literal["plan", "retrieve", "context", "correct", "verify"]
    result: NotRequired[str]
    count: NotRequired[int]


class AgentAnswer(TypedDict):
    text: str
    kind: Literal["extract", "visual"]
    citation: int


class AgentResult(TypedDict):
    strategy: str
    steps: list[AgentStep]
    limitations: list[str]
    items: list[AgentHit]
    alternatives: NotRequired[list[AgentHit]]
    state: Literal["grounded", "matches", "insufficient"]
    answer: AgentAnswer | None


class CatalogName(Contract):
    id: UUID
    title: str


class CatalogSummary(CatalogName):
    duration_ms: int | None
    frame_count: int
    cue_count: int
    preview_asset_id: UUID | None


class ResumableJob(Contract):
    id: UUID
    stage: str
    revision: int
    state: Literal["paused", "failed", "interrupted"]


class CatalogVideo(CatalogSummary):
    clip_count: int | None
    can_reindex: bool
    resumable: list[ResumableJob]


class CatalogPage(Contract):
    items: list[CatalogVideo] | list[CatalogSummary] | list[CatalogName]
    snapshot: UUID | None
    next_cursor: None
    epoch: str


class Bounds(Contract):
    start_ms: int
    end_ms: int


class CaptionPreview(Bounds):
    id: UUID
    title: str
    video_id: UUID
    excerpt: str


class CaptionHit(CaptionPreview):
    revision_id: UUID
    segment_id: UUID
    edited: bool
    language: str
    channel: str
    score: float
    explanation: explain.Explanation
    timing_level: Literal["cue"]
    citation_ids: list[UUID]


class EstimatedTiming(Contract):
    timing: Literal["estimated"]


class UnknownTiming(Contract):
    """Older observations may have no timing estimate."""


class CaptionCitation(Contract):
    id: UUID
    video_id: UUID
    revision_id: UUID
    generation_id: UUID
    observation_ids: list[UUID]
    span: Bounds
    uncertainty_ms: Uncertainty | EstimatedTiming | UnknownTiming
    method: str
    channel: str
    verification_state: Literal["reviewed_edit", "automatic_transcript", "supplied_text"]


class Claim(Contract):
    text: str
    citation_ids: list[UUID]


class ExtractAnswer(Contract):
    state: Literal["supported", "insufficient"]
    claims: list[Claim]
    limitations: list[str]


class SearchCoverage(Contract):
    complete_for_indexed_scope: bool
    matching_cues: int | None = None
    indexing: list[str] | None = None
    needs_attention: list[str] | None = None


class LabelObservation(Contract):
    label: str
    at: int


class SceneMatch(Contract):
    """A checked visual action. The label observations are separate evidence."""

    video_id: UUID
    title: str
    start_ms: int
    end_ms: int
    frame_ms: int
    action_supported: Literal[True]
    observations: list[LabelObservation]


class SearchEnvelope(Contract):
    state: Literal["complete", "partial", "insufficient_evidence", "unavailable"]
    epoch: str
    run_id: UUID
    items: list[CaptionHit]
    citations: list[CaptionCitation]
    answer: ExtractAnswer | None
    mode: Literal["fast", "accurate", "exhaustive"] | None = None
    snapshot: UUID | None = None
    coverage: SearchCoverage | None = None
    nearby: list[dict] | None = None
    best_scene: SceneMatch | None = None
    interpretation: Literal["motion", "appearance", "other", "unavailable"] | None = None


class TrackMatches(Contract):
    items: list[dict]
    more: bool


class RankedMedia(BaseModel):
    # Channel-specific evidence (visual, sound, OCR, joint and person)
    # must be retained through JSON response validation.
    model_config = ConfigDict(extra="allow")
    items: list[dict]
    missing: list[str]
    has_more: bool | None = None


class MediaSearchResult(SearchEnvelope):
    kind: Literal["media"]
    next_cursor: str | None
    retrieval: RankedMedia | None = None
    named_clips: TrackMatches | None = None
    overlap_clips: TrackMatches | None = None


class MeasuredClip(Bounds):
    number: int
    video_id: UUID
    title: str
    duration_ms: int


class Measurement(Contract):
    operation: Literal["count", "duration", "first", "last", "all"]
    text: str
    channel: Literal["subtitle", "ocr", "face", "voice", "mask", "object", "sound"]
    count: int | None
    total_ms: int | None
    recordings: int
    matched_recordings: int
    clips: list[MeasuredClip]
    more: bool


class MeasuredSearchResult(SearchEnvelope):
    kind: Literal["measure"]
    measure: Measurement


class TrackSearchResult(SearchEnvelope):
    kind: Literal["tracks"]
    tracks: TrackMatches
    track_kind: str


class AgentSearchResult(SearchEnvelope):
    kind: Literal["agent"]
    agent: AgentResult


class SearchResult(
    RootModel[
        Annotated[
            MediaSearchResult | MeasuredSearchResult | TrackSearchResult | AgentSearchResult,
            Field(discriminator="kind"),
        ]
    ]
):
    pass


class SearchStep(Contract):
    stage: str
    elapsed_ms: int


class ProgressEvent(Contract):
    event: Literal["progress"]
    data: SearchStep


class CaptionBatch(Contract):
    items: list[CaptionPreview]


class CaptionsEvent(Contract):
    event: Literal["captions"]
    data: CaptionBatch


class RankingEvent(Contract):
    event: Literal["ranking"]
    data: MediaSearchResult


class ResultEvent(Contract):
    event: Literal["result"]
    data: SearchResult


class SearchFailure(Contract):
    status: int


class ErrorEvent(Contract):
    event: Literal["error"]
    data: SearchFailure


SearchEvent = Annotated[
    ProgressEvent | CaptionsEvent | RankingEvent | ResultEvent | ErrorEvent,
    Field(discriminator="event"),
]


def register_events(schema):
    """Describe parsed SSE frames separately from the collected JSON response."""
    models = schema["components"]["schemas"]
    event = TypeAdapter(SearchEvent).json_schema(ref_template="#/components/schemas/{model}")
    for name, model in event.pop("$defs").items():
        models.setdefault(name, model)
    models["SearchEvent"] = event
