from math import ceil, floor
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    computed_field,
    model_validator,
)

from .clock import to_elapsed

ID = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
Tick = Annotated[
    int, Field(ge=-(2**63), lt=2**63), PlainSerializer(str, return_type=str, when_used="json")
]
Positive = Annotated[int, Field(gt=0)]


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Scope(Contract):
    tenant_id: ID
    library_id: ID


class MediaRevision(Scope):
    video_id: ID
    revision_id: ID
    version: Positive


class StreamClock(Contract):
    origin_pts: Tick
    tb_num: Positive
    tb_den: Positive


class Span(StreamClock):
    continuity_id: ID
    start_pts: Tick
    end_pts: Tick

    @model_validator(mode="wrap")
    @classmethod
    def validate_display_bounds(cls, data, handler):
        if not isinstance(data, dict):
            return handler(data)
        values = data.copy()
        supplied = {key: values.pop(key) for key in ("start_ms", "end_ms") if key in values}
        result = handler(values)
        if any(value != getattr(result, key) for key, value in supplied.items()):
            raise ValueError("Display bounds disagree with source ticks")
        return result

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.end_pts <= self.start_pts:
            raise ValueError("Invalid span")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def start_ms(self) -> int:
        return floor(to_elapsed(self.start_pts, self) * 1000)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def end_ms(self) -> int:
        return ceil(to_elapsed(self.end_pts, self) * 1000)


class Uncertainty(Contract):
    start: tuple[int, int]
    end: tuple[int, int]

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if any(low > high for low, high in [self.start, self.end]):
            raise ValueError("Reversed uncertainty")
        return self


class Observation(Span):
    id: ID
    video_id: ID
    revision_id: ID
    stream_id: ID
    generation_id: ID
    epoch: Tick
    channel: ID
    uncertainty_ms: Uncertainty
    text: str | None = None
    language: ID
    confidence: float | None = Field(None, ge=0, le=1)
    method: ID
    provider_key: ID
    evidence_ids: tuple[ID, ...]


class Coverage(Contract):
    channel: ID
    predicate_class: ID
    method: ID
    span: Span
    state: Literal[
        "observed",
        "verified_complete",
        "provisional",
        "gap",
        "unavailable",
        "withheld",
        "failed",
        "not_requested",
    ]
    reason: str | None = None


class ModelKey(Contract):
    provider: ID
    immutable_revision: ID
    processor_revision: ID
    tokenizer_revision: ID


class Citation(Contract):
    video_id: ID
    revision_id: ID
    generation_id: ID
    observation_ids: tuple[ID, ...] = Field(min_length=1)
    supporting_review_ids: tuple[ID, ...]
    span: Span
    uncertainty_ms: Uncertainty
    method: ID
    channel: ID
    verification_state: ID
    destination: ID


class StageReceipt(Scope):
    work_key: ID
    batch_no: int = Field(ge=0)
    cursor: Tick
    output_digest: ID
    row_count: int = Field(ge=0)
