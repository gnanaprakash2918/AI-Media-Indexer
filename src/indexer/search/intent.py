"""Soft preferences for unconstrained All media searches."""

import re
from dataclasses import dataclass

from indexer.search.parse import spoken_topic

VISUAL = frozenset({"frame", "object", "mask", "face"})
# An attribute is a useful visual preference, but still allow hybrid retrieval
# for ambiguous noun phrases. A color never selects an identity.
APPEARANCE = VISUAL - {"face"}
SPEECH = frozenset({"transcript", "keyword", "bm25", "voice"})
SOUND = frozenset({"sound"})
SCREEN = frozenset({"ocr"})

INTERACTION = r"(?:kiss(?:es|ed|ing)?|embrac(?:e|es|ed|ing)|hug(?:s|ged|ging)?)"

EXIT = (
    r"(?:(?:walk(?:s|ed|ing)?|step(?:s|ped|ping)?|get(?:s|ting)?|got|"
    r"com(?:e|es|ing)|came|climb(?:s|ed|ing)?|jump(?:s|ed|ing)?|run(?:s|ning)?|ran) out of"
    r"|exit(?:s|ed|ing)?|emerg(?:e|es|ed|ing) from)"
)

MOTION = re.compile(
    rf"\b(?:{EXIT}|walk(?:s|ing)|running|jump(?:s|ing)|enter(?:s|ing)|lift(?:s|ing)|opening|cutting"
    r"|rid(?:e|es|ing)|throw(?:s|ing)|catch(?:es|ing)|climb(?:s|ing)|kick(?:s|ing)"
    r"|push(?:es|ing)|pull(?:s|ing)|pour(?:s|ing)|pick(?:s|ing) up|put(?:s|ting) down"
    rf"|driving|dancing|perform(?:s|ing|ed)?|gestur(?:es|ing)|bowing|exchang(?:es|ing)|{INTERACTION}|waving)\b",
    re.IGNORECASE,
)
_APPEARANCE = re.compile(
    r"\b(?:red|orange|yellow|green|blue|purple|pink|brown|black|white|gr[ae]y|silver|"
    r"golden|violet|turquoise|striped|spotted|checkered|plaid)\s+(?!and\b|or\b)[a-z]{2,}\b",
    re.IGNORECASE,
)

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
    r"\b(?:see|seen|visible|appears?|wear(?:s|ing)|hold(?:s|ing)|carrying|standing"
    r"|sitting|looking|smiling|pictured|foreground|background|showing|kneeling)\b|"
    + MOTION.pattern,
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

    def retrieval_weights(self):
        """The combined list already reflects all requested channels."""
        if not self.focus:
            return {}
        return {
            "combined": 1.0,
            "terms": 1.0 if self.focus & SPEECH else 0.35,
            "frames": 1.0 if self.focus & VISUAL else 0.35,
        }

    def channel_weights(self):
        """Keep object presence and scene similarity separate for action requests."""
        if not self.focus:
            return {}
        weights = dict.fromkeys(self.focus, 1.0)
        if self.focus & VISUAL and (_VISUAL.search(self.visual) or _APPEARANCE.search(self.visual)):
            # An object class cannot establish the requested attribute or action.
            weights.update(object=0.55, mask=0.55)
        return weights


def media_intent(query: str) -> MediaIntent:
    if topic := spoken_topic(query.strip()):
        return MediaIntent(query, topic, query, SPEECH)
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
        elif _APPEARANCE.search(part):
            kind, text = APPEARANCE, part
        else:
            kind, text = frozenset(), part
        clauses.setdefault(kind, []).append(text)

    def target(kind):
        if not clauses.get(kind) or frozenset() in clauses:
            return query
        return " and ".join(clauses[kind])

    return MediaIntent(target(VISUAL), target(SPEECH), target(SCREEN), frozenset().union(*clauses))
