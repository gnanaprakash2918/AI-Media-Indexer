"""A closed grammar for subtitle lookup. Unsupported clauses never get dropped."""

import re
from dataclasses import dataclass
from typing import Literal

QUOTE = r'(?:"([^"]+)"|“([^”]+)”)'
COMBINED = re.compile(rf"show\s+{QUOTE}\s+during\s+{QUOTE}", re.IGNORECASE)
SIMULTANEOUS = re.compile(
    rf'([^"“”]+?)\s+(?:while|when|as)\s+(?:(?:the\s+)?(?:captions?|subtitles?)\s+'
    rf"(?:say|says|read|reads)|someone\s+says)\s+{QUOTE}[.?!]?",
    re.IGNORECASE,
)
QUESTION = re.compile(
    rf"(?:(?:when|where) (?:do the subtitles mention|does the transcript mention) {QUOTE}"
    rf"|(?:when|where) (?:is|was) {QUOTE} mentioned(?: in the subtitles)?)\??",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Lookup:
    kind: Literal["question", "exact", "terms", "unsupported"]
    text: str
    visual: str | None = None


def parse_subtitles(raw: str) -> Lookup:
    query = raw.strip()
    if not query or len(query) > 4096:
        raise ValueError("Invalid query length")
    if paired := COMBINED.fullmatch(query) or SIMULTANEOUS.fullmatch(query):
        scene, phrase = (v for v in paired.groups() if v is not None)
        if not phrase.strip() or not 0 < len(scene.strip()) <= 420:
            raise ValueError("Invalid combined query")
        return Lookup("exact", phrase, scene.strip())
    question = QUESTION.fullmatch(query)
    if match := question or re.fullmatch(QUOTE, query):
        phrase = next(group for group in match.groups() if group is not None)
        if not phrase.strip():
            raise ValueError("Empty quote")
        return Lookup("question" if question else "exact", phrase)
    if query.endswith(("?", "؟", "？")) or re.match(
        r"^(who|what|when|where|why|how|which)\b", query, re.IGNORECASE
    ):
        return Lookup("unsupported", "")
    if re.search('["“”]', query):
        raise ValueError("Expected a single quoted phrase")
    return Lookup("terms", query)
