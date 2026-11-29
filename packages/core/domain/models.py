from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TimeSpanMs(BaseModel):
    """Immutable integer-millisecond time span."""

    model_config = ConfigDict(frozen=True)

    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_order(self) -> TimeSpanMs:
        if self.end_ms < self.start_ms:
            raise ValueError(
                f"end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms})"
            )
        return self


class NormBox(BaseModel):
    """Immutable normalized [0.0, 1.0] bounding box."""

    model_config = ConfigDict(frozen=True)

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> NormBox:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid NormBox coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        return self


class EventRecord(BaseModel):
    """Immutable indexed event within a media asset."""

    model_config = ConfigDict(frozen=True)

    event_id: UUID
    media_id: UUID
    span: TimeSpanMs
    caption: str = ""
    transcript: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalEntity(BaseModel):
    """Immutable canonical entity tracked across events."""

    model_config = ConfigDict(frozen=True)

    entity_id: UUID
    media_id: UUID
    label: str
    aliases: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class EntityEventCaption(BaseModel):
    """Immutable entity-grounded caption for a specific event."""

    model_config = ConfigDict(frozen=True)

    entity_id: UUID
    event_id: UUID
    span: TimeSpanMs
    box: NormBox | None = None
    caption: str


class SceneRecord(BaseModel):
    """Immutable scene segment grouping one or more events."""

    model_config = ConfigDict(frozen=True)

    scene_id: UUID
    media_id: UUID
    span: TimeSpanMs
    summary: str = ""
    event_ids: tuple[UUID, ...] = ()


class QueryPlan(BaseModel):
    """Immutable retrieval plan produced by the query planner."""

    model_config = ConfigDict(frozen=True)

    raw_query: str
    sub_queries: tuple[str, ...] = ()
    filters: dict[str, Any] = Field(default_factory=dict)
    modalities: tuple[str, ...] = ("vision", "text", "audio")
    visual: str = ""
    visual_en: str = ""
    speech: str = ""
    ocr: str = ""
    audio: str = ""
    entities: tuple[str, ...] = ()
    anchor: str = ""
    relation: str = ""
    level: str = "event"


class SearchHit(BaseModel):
    """Immutable search result returned by retrieval."""

    model_config = ConfigDict(frozen=True)

    media_id: UUID
    event_id: UUID | None = None
    scene_id: UUID | None = None
    span: TimeSpanMs
    score: float
    snippet: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
