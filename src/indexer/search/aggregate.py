"""Explicit, source-local questions over complete published interval streams."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Measure:
    operation: str
    channel: str
    text: str


def parse_measure(query: str) -> Measure | None:
    text = query.strip().removesuffix("?").strip()
    text = re.sub(r"^how many times was\s+", "count ", text, flags=re.IGNORECASE)
    text = re.sub(r"^(first|last) occurrence of\s+", r"\1 ", text, flags=re.IGNORECASE)
    sound = re.fullmatch(r'how many times did (?:the )?([^"?]{1,80}) sound', text, re.IGNORECASE)
    if sound and sound[1].strip():
        return Measure("count", "sound", sound[1].strip())
    voice = re.fullmatch(r'how long did ([^"?]{1,64}) speak', text, re.IGNORECASE)
    if voice and voice[1].strip():
        return Measure("duration", "voice", voice[1].strip())
    face = re.fullmatch(r'(first|last) appearance of ([^"?]{1,64})', text, re.IGNORECASE)
    if face and face[2].strip():
        return Measure(face[1].lower(), "face", face[2].strip())
    match = re.fullmatch(
        r"(count|how many times|duration of|first|last|all occurrences of)\s+"
        r"(?:(sound|object|screen text|voice|face|mask|transcript)\s+)?"
        r'["“]([^"“”]{1,160})["”](?:\s+(?:was )?(?:said|spoken|mentioned))?',
        text,
        re.IGNORECASE,
    )
    if not match or not match[3].strip():
        return None
    op = match[1].lower().split()[0]
    channel = (match[2] or "subtitle").lower()
    return Measure(
        {"how": "count"}.get(op, op),
        {"screen text": "ocr", "transcript": "subtitle"}.get(channel, channel),
        match[3],
    )


class Intervals:
    """Consume sorted half-open spans with O(page size) retained evidence."""

    def __init__(self, operation, offset, limit):
        self.operation = operation
        self.offset = offset
        self.limit = limit
        self.clips: list[dict] = []
        self.scanned = self.matched = self.count = self.total = self.results = 0
        self.pending: dict | None = None
        self.first = True

    def source(self, row):
        self._finish(last=True)
        self.recording = row
        self.first = True
        self.scanned += 1

    def add(self, start, end):
        if not 0 <= start < end <= self.recording.duration_ms:
            raise ValueError("Observation outside recording")
        if self.pending:
            if start < self.pending["start_ms"]:
                raise ValueError("Unordered evidence")
            if start < self.pending["end_ms"]:
                self.pending["end_ms"] = max(end, self.pending["end_ms"])
                return
            self._finish(last=False)
        self.pending = {
            "video_id": self.recording.video,
            "title": self.recording.title,
            "duration_ms": self.recording.duration_ms,
            "start_ms": start,
            "end_ms": end,
        }

    def _finish(self, *, last):
        span = self.pending
        if span is None:
            return
        self.count += 1
        self.matched += self.first
        self.total += span["end_ms"] - span["start_ms"]
        if (self.operation != "first" or self.first) and (self.operation != "last" or last):
            if self.offset <= self.results < self.offset + self.limit:
                self.clips.append(span | {"number": self.count})
            self.results += 1
        self.first = False
        self.pending = None

    def summary(self):
        self._finish(last=True)
        return {
            "operation": self.operation,
            "recordings": self.scanned,
            "matched_recordings": self.matched,
            "count": self.count if self.scanned else None,
            "total_ms": self.total if self.scanned else None,
            "clips": self.clips,
            "more": self.results > self.offset + len(self.clips),
        }
