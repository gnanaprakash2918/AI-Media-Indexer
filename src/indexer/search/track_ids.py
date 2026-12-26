"""Recording-local numbers and exact public track or group references."""

import re
from dataclasses import dataclass
from uuid import UUID

UUID_TEXT = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
PREFIX = re.compile(r"^(?:show\s+)?(faces?|voices?|speakers?)(?=[\s_:#=\-]|$)\s*", re.IGNORECASE)
MARKER = re.compile(r"^(?:[_-]?(?:(group|track)[\s_-]+)?id\b\s*[:=]?\s*#?|[:=#])\s*", re.IGNORECASE)
REFERENCE = re.compile(
    rf"({UUID_TEXT}|[0-9]{{1,6}})(?:\s+(with|saying)\s+(.{{1,160}}))?", re.IGNORECASE
)


@dataclass(frozen=True)
class TrackRef:
    value: UUID
    group: bool = False


def reference(text: str, channel: str | None = None):
    """Return None for ordinary names and words. Explicit invalid IDs fail closed."""
    text = text.strip()
    if not channel and re.fullmatch(UUID_TEXT, text, re.IGNORECASE):
        return "track", TrackRef(UUID(text)), ""
    prefix = PREFIX.match(text)
    kind = channel
    if prefix:
        kind = "face" if prefix[1].lower().startswith("face") else "voice"
        text = text[prefix.end() :]
    elif not channel:
        return None
    marker = MARKER.match(text)
    group = bool(marker and marker[1] and marker[1].lower() == "group")
    if marker:
        text = text[marker.end() :]
    elif not re.match(rf"^(?:{UUID_TEXT}|[0-9]+)(?:\s|$)", text, re.IGNORECASE):
        return None
    parsed = REFERENCE.fullmatch(text)
    if not parsed or (channel and (channel != kind or parsed[2])):
        raise ValueError("Expected a matching track reference")
    raw, relation, clause = parsed.groups()
    words = (clause or "").strip('" ')
    if relation and (not words or (kind == "face" and relation.lower() == "saying")):
        raise ValueError("Invalid track condition")
    if raw.isdecimal():
        if group or int(raw) < 1:
            raise ValueError("Invalid track number")
        return kind, int(raw), words
    return kind, TrackRef(UUID(raw), group), words
