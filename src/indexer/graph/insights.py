"""Recording-local insight groups. References point into the ordered evidence list."""

from collections import Counter, defaultdict
from typing import Literal
from uuid import UUID

import regex

from indexer.domain.clock import duration_union
from indexer.domain.types import Contract
from indexer.search.agent import STOP
from indexer.search.evidence import WORD, normalized

Channel = Literal["subtitle", "ocr", "object", "sound", "face", "voice", "scene"]
Category = Literal[
    "keyword", "phrase", "mention", "language", "ocr", "object", "sound", "face", "voice", "scene"
]
COMMON = STOP | {
    "as",
    "been",
    "but",
    "by",
    "he",
    "her",
    "here",
    "him",
    "his",
    "if",
    "into",
    "its",
    "just",
    "my",
    "or",
    "our",
    "out",
    "she",
    "so",
    "some",
    "than",
    "their",
    "them",
    "then",
    "they",
    "up",
    "who",
    "your",
}
# These are strings worth inspecting. Never bind a mention to a tracked person.
MENTION = regex.compile(
    r"(?<!\w)(?:[#@][\p{L}\p{M}\p{N}_]{2,60}|[\p{Lu}]{2,12}[-_]\d{1,16}"
    r"|\d{4}[-/]\d{1,2}[-/]\d{1,2}|\p{Sc}\s?\d{1,12}(?:[.,]\d{1,3})*"
    r"|\p{Lu}{2,12}|(?:\p{Lu}[\p{L}\p{M}]{1,30}\h+){1,3}\p{Lu}[\p{L}\p{M}]{1,30})(?!\w|[-_]\d)"
)


class Observation(Contract):
    id: UUID
    kind: Channel
    start_ms: int
    end_ms: int
    text: str
    language: str | None = None
    version: int | None = None
    track_id: UUID | None = None
    confidence: float | None = None


class Group(Contract):
    kind: Category
    label: str
    instances: list[int]
    covered_ms: int


class Section(Contract):
    label: str
    start_ms: int
    end_ms: int
    instances: list[int]
    representative: int


class Report(Contract):
    observations: list[Observation]
    groups: list[Group]
    sections: list[Section]
    limited_suggestions: bool


class VideoReport(Report):
    snapshot: str
    video_id: UUID
    revision_id: UUID
    generation: UUID
    duration_ms: int
    start_ms: int
    end_ms: int


class Oversized(ValueError):
    pass


def terms(text):
    """Do not create phrases across punctuation, stop words or cue boundaries."""
    previous: list[str] = []
    end = 0
    for match in WORD.finditer(text):
        word = match.group()
        if not text[end : match.start()].isspace():
            previous.clear()
        end = match.end()
        if len(word) > 64 or normalized(word) in COMMON or word.isdecimal():
            previous.clear()
            continue
        previous.append(word)
        previous = previous[-3:]
        yield "keyword", word
        for width in range(2, len(previous) + 1):
            yield "phrase", " ".join(previous[-width:])


def topic_sections(rows, by_row, labels, start, end):
    """Extract contiguous sections using gaps and changes in local vocabulary."""
    current: list[int] = []
    vocabulary: set = set()
    last = start

    def section():
        counts = Counter(key for i in current for key in by_row[i])
        # Prefer repeated phrases and a passage that actually contains the title.
        best = max(counts, key=lambda key: (counts[key], key[0] == "phrase", len(key[1])))
        anchor = max(
            (i for i in current if best in by_row[i]),
            key=lambda i: (rows[i].kind == "subtitle", sum(counts[k] for k in by_row[i])),
        )
        return Section(
            label=labels[best],
            start_ms=max(start, rows[current[0]].start_ms),
            end_ms=min(last, end),
            instances=current,
            representative=anchor,
        )

    for i, keys in by_row.items():
        at = max(start, rows[i].start_ms)
        if current:
            age = at - max(start, rows[current[0]].start_ms)
            if at >= last and (
                at - last >= 12000
                or age >= 120000
                or (age >= 15000 and vocabulary.isdisjoint(keys))
            ):
                yield section()
                current = []
                vocabulary.clear()
        current.append(i)
        vocabulary.update(keys)
        last = max(last, rows[i].end_ms)
    if current:
        yield section()


def analyze(rows: list[Observation], start: int, end: int) -> Report:
    # Count a term once per source interval. Overlapping intervals stay
    # individually inspectable but contribute to coverage only once.
    postings: dict[tuple, list[int]] = defaultdict(list)
    labels: dict[tuple, str] = {}
    by_row = {}
    work = 0

    def add(i, kind, label, *, identity=None):
        key = (kind, normalized(label), identity)
        labels.setdefault(key, label)
        indices = postings[key]
        if not indices or indices[-1] != i:
            indices.append(i)
        return key

    for i, row in enumerate(rows):
        if row.kind != "subtitle":
            identity = row.track_id if row.kind in ("voice", "face") else None
            add(i, row.kind, row.text, identity=identity)
        elif row.language:
            add(i, "language", row.language)
        if row.kind not in ("subtitle", "ocr"):
            continue
        keys: dict[tuple, None] = {}
        for kind, label in terms(row.text):
            work += 1
            if work > 150000:
                raise Oversized
            keys[add(i, kind, label)] = None
        if keys:
            by_row[i] = keys
        for match in MENTION.finditer(row.text):
            add(i, "mention", match.group())

    grouped: dict[str, list[Group]] = defaultdict(list)
    for key, indices in postings.items():
        kind = key[0]
        if kind == "phrase" and len(indices) < 2:
            continue
        span = duration_union(
            (max(rows[i].start_ms, start), min(rows[i].end_ms, end)) for i in indices
        )
        grouped[kind].append(
            Group(kind=kind, label=labels[key], instances=indices, covered_ms=span)
        )

    groups = []
    limited = False
    for kind, values in grouped.items():
        values.sort(key=lambda g: (-len(g.instances), -g.covered_ms, g.instances[0], g.label))
        if kind in ("keyword", "phrase", "mention") and len(values) > 80:
            limited = True
            values = values[:80]
        groups.extend(values)
    return Report(
        observations=rows,
        groups=groups,
        sections=list(topic_sections(rows, by_row, labels, start, end)),
        limited_suggestions=limited,
    )
