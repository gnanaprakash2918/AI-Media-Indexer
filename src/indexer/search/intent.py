"""Soft preferences for unconstrained All media searches."""

import re
from dataclasses import dataclass

VISUAL = frozenset({"frame", "object", "mask", "face"})
SPEECH = frozenset({"transcript", "keyword", "voice"})
SOUND = frozenset({"sound"})
SCREEN = frozenset({"ocr"})

_SCREEN = re.compile(
    r"\b(?:(?:sign|screen|label|poster|banner|board|slide|title)\s+(?:reads?|says?|shows?)"
    r"|(?:on[- ]screen text|text on (?:the )?screen|written on (?:the )?sign|ocr)"
    r"(?:\s+(?:reads?|says?))?)\b[\s:]*",
    re.IGNORECASE,
)
_SPEECH = re.compile(
    r"\b(?:say(?:s|ing)?|said|mentions?|mentioned|mentioning|discuss(?:es|ing|ed)?"
    r"|(?:talk(?:s|ing|ed)?|speak(?:s|ing)?|spoke)(?:\s+about)?"
    r"|subtitles?|transcript|dialogue|narrat(?:ion|ing))\b[\s:]*",
    re.IGNORECASE,
)
_VISUAL = re.compile(
    r"\b(?:see|seen|visible|appears?|wear(?:s|ing)|hold(?:s|ing)|carrying|lift(?:s|ing)"
    r"|enter(?:s|ing)|jump(?:s|ing)|walk(?:s|ing)|running|opening|cutting|driving|standing"
    r"|sitting|looking|smiling|dancing|pictured|foreground|background)\b",
    re.IGNORECASE,
)
_SOUND = re.compile(
    r"\b(?:hear|heard|hearing|sounds?|noise|audio|applause|music|siren|ringing|"
    r"bark(?:s|ing)?|laughter|cheering|clapping|footsteps|singing)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MediaIntent:
    visual: str
    speech: str
    screen: str
    focus: frozenset[str] = frozenset()


def media_intent(query: str) -> MediaIntent:
    # Split only when each side has its own cue. Keep unrecognized descriptions
    # (including other languages) intact for both multilingual encoders.
    parts = re.split(r"\s+(?:while|and|as)\s+", query, flags=re.IGNORECASE)
    clauses: dict[frozenset[str], list[str]] = {}
    for part in parts:
        if screen := _SCREEN.search(part):
            kind, text = SCREEN, part[screen.end() :].strip() or part
        elif speech := _SPEECH.search(part):
            kind, text = SPEECH, part[speech.end() :].strip() or part
        elif _SOUND.search(part):
            kind, text = SOUND, part
        elif _VISUAL.search(part):
            kind, text = VISUAL, part
        else:
            kind, text = frozenset(), part
        clauses.setdefault(kind, []).append(text)

    def target(kind):
        if not clauses.get(kind) or frozenset() in clauses:
            return query
        return " and ".join(clauses[kind])

    return MediaIntent(target(VISUAL), target(SPEECH), target(SCREEN), frozenset().union(*clauses))
