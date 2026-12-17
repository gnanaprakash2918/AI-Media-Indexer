from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class TimeSpanMs(BaseModel):
    """Half-open presentation-time interval [start_ms, end_ms)."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_order(self) -> TimeSpanMs:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms ({self.end_ms}) must be > start_ms ({self.start_ms})")
        return self

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class NormBox(BaseModel):
    """Normalized [0, 1] bounding box in frame coordinates."""

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> NormBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(f"Invalid NormBox coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})")
        return self


class NamedEntityBox(BaseModel):
    """Tracked person or entity bounding box overlay for the player."""

    entity_id: UUID | None = None
    track_id: str
    name: str | None = None
    label: str = "person"
    box: NormBox
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    color: str = "#ef4444"  # Crisp red highlight for named/tracked entities


class DiarizedTurn(BaseModel):
    """Speaker-attributed transcript turn."""

    speaker_id: str
    speaker_name: str | None = None
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str
    language: str = "en"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class QueryPlan(BaseModel):
    """Structured multimodal query decomposition for hybrid retrieval."""

    raw_query: str
    visual: str = ""
    speech: str = ""
    ocr: str = ""
    audio: str = ""
    entities: list[str] = Field(default_factory=list)
    temporal_relation: str | None = None  # before | after | within | first | last | count


class SearchHit(BaseModel):
    """Single grounded retrieval result returned to the UI or agent."""

    video_id: UUID
    event_id: UUID | None = None
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    best_frame_ms: int | None = None
    score: float
    snippet: str = ""
    matched_modalities: list[str] = Field(default_factory=list)
    entity_boxes: list[NamedEntityBox] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
