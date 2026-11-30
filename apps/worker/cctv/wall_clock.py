from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta

_FILENAME_ISO_RE = re.compile(
    r"(?<!\d)(\d{4})[-_.]?(\d{2})[-_.]?(\d{2})[T_\-\s.]*(\d{2})[:\-_.]?(\d{2})[:\-_.]?(\d{2})(?!\d)"
)
_OCR_YMD_RE = re.compile(
    r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})\s+(\d{1,2}):(\d{2}):(\d{2})(?!\d)"
)
_OCR_DMY_MDY_RE = re.compile(
    r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](\d{4})\s+(\d{1,2}):(\d{2}):(\d{2})(?!\d)"
)
_CAMERA_RE = re.compile(r"(cam(?:era)?[_\-]?\d+|gate[_\-]?\d+|dock[_\-]?\d+)", re.IGNORECASE)
_QUERY_ISO_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)\b"
)
_QUERY_HMS_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")


def _parse_iso_datetime(raw: str) -> datetime | None:
    txt = raw.strip()
    if not txt:
        return None
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _valid_dt(year: int, month: int, day: int, hour: int, minute: int, second: int) -> datetime | None:
    try:
        if year < 1990 or year > 2100:
            return None
        return datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    except ValueError:
        return None


def extract_wall_clock_start(
    *,
    container_tags: Mapping[str, object] | None = None,
    filename: str | None = None,
    ocr_texts: Sequence[str] | None = None,
) -> tuple[datetime | None, str | None]:
    """Extract UTC wall-clock start time in priority order: metadata -> filename -> clock_ocr."""
    if container_tags:
        for key in (
            "creation_time",
            "com.apple.quicktime.creationdate",
            "date",
            "start_time",
        ):
            val = container_tags.get(key)
            if isinstance(val, str):
                parsed = _parse_iso_datetime(val)
                if parsed is not None:
                    return parsed, "metadata"

    if filename:
        m = _FILENAME_ISO_RE.search(filename)
        if m:
            dt = _valid_dt(*(int(g) for g in m.groups()))
            if dt is not None:
                return dt, "filename"

    if ocr_texts:
        for txt in ocr_texts:
            m1 = _OCR_YMD_RE.search(txt)
            if m1:
                dt = _valid_dt(*(int(g) for g in m1.groups()))
                if dt is not None:
                    return dt, "clock_ocr"
            m2 = _OCR_DMY_MDY_RE.search(txt)
            if m2:
                a, b, yr, hh, mm, ss = (int(g) for g in m2.groups())
                # Disambiguate MM/DD vs DD/MM
                month, day = (a, b) if a <= 12 else (b, a)
                dt = _valid_dt(yr, month, day, hh, mm, ss)
                if dt is not None:
                    return dt, "clock_ocr"

    return None, None


def extract_camera_id(
    filename: str | None = None,
    container_tags: Mapping[str, object] | None = None,
) -> str | None:
    """Infer camera identifier from container metadata or filename."""
    if container_tags:
        for key in ("camera_id", "title", "location"):
            val = container_tags.get(key)
            if isinstance(val, str) and val.strip():
                if key == "camera_id":
                    return val.strip().lower()
                m = _CAMERA_RE.search(val)
                if m:
                    return m.group(1).lower().replace("-", "_")
    if filename:
        m = _CAMERA_RE.search(filename)
        if m:
            return m.group(1).lower().replace("-", "_")
    return None


def video_offset_to_wall_clock(captured_at: datetime, offset_ms: int) -> datetime:
    base = captured_at.replace(tzinfo=UTC) if captured_at.tzinfo is None else captured_at.astimezone(UTC)
    return base + timedelta(milliseconds=max(0, int(offset_ms)))


def wall_clock_to_video_offset_ms(captured_at: datetime, wall_clock: datetime) -> int:
    base = captured_at.replace(tzinfo=UTC) if captured_at.tzinfo is None else captured_at.astimezone(UTC)
    target = wall_clock.replace(tzinfo=UTC) if wall_clock.tzinfo is None else wall_clock.astimezone(UTC)
    return round((target - base).total_seconds() * 1000.0)


def parse_wall_clock_query(
    query: str,
    *,
    reference_date: datetime | None = None,
) -> tuple[datetime | None, datetime | None]:
    """Parse ISO or HH:MM(:SS) wall-clock start/end bounds from a natural-language query."""
    iso_matches = [_parse_iso_datetime(m.group(0)) for m in _QUERY_ISO_RE.finditer(query)]
    iso_clean = [d for d in iso_matches if d is not None]
    if len(iso_clean) >= 2:
        return min(iso_clean[0], iso_clean[1]), max(iso_clean[0], iso_clean[1])
    if len(iso_clean) == 1:
        return iso_clean[0], None

    if reference_date is not None:
        base_day = (
            reference_date.replace(tzinfo=UTC)
            if reference_date.tzinfo is None
            else reference_date.astimezone(UTC)
        ).date()
        hms_times: list[datetime] = []
        for m in _QUERY_HMS_RE.finditer(query):
            hh, mm = int(m.group(1)), int(m.group(2))
            ss = int(m.group(3) or 0)
            dt = _valid_dt(base_day.year, base_day.month, base_day.day, hh, mm, ss)
            if dt is not None:
                hms_times.append(dt)
        if len(hms_times) >= 2:
            return min(hms_times[0], hms_times[1]), max(hms_times[0], hms_times[1])
        if len(hms_times) == 1:
            return hms_times[0], None

    return None, None
