"""Bind a spoken topic and a visible subject independently, before ranking."""

import re
import unicodedata
from dataclasses import dataclass

from .track_ids import reference

# Stop a conjunction only at the beginning of another subject + predicate.
_SAYS = re.compile(
    r"\s+(?:(?:is|was)\s+)?(?:(?:speaking|speaks?|spoke)\s+(?:about|of)|talk(?:ing|s|ed)?\s+about|"
    r"discuss(?:es|ed|ing)?|mention(?:s|ed|ing)?|says?|said|saying)\s+",
    re.IGNORECASE,
)
_NEXT = re.compile(
    r"(?:,\s*|\s+)(?:and|while|as|when)\s+"
    r"(?P<face>[\w#.'’:=\-]+(?:\s+[\w#.'’:=\-]+){0,4}?),?\s+"
    r"(?P<visual>(?:(?:is|was)\s+)?(?:wearing|wears|dressed|in|with|appears?|"
    r"[\w]+(?:es|s|ing|ed))\b.+)$",
    re.IGNORECASE,
)
_PREFIX = re.compile(
    r"^(?:(?:find|show|fetch|get|locate|play|give)(?:\s+me)?\s+)?"
    r"(?:(?:the|a|an)\s+)?(?:(?:clip|segment|moment|part|scene|video)\s+)?"
    r"(?:(?:where|when|in which)\s+)?",
    re.IGNORECASE,
)
_STOP = {
    "a",
    "an",
    "the",
    "with",
    "at",
    "of",
    "about",
    "to",
    "for",
    "is",
    "was",
    "are",
    "were",
    "on",
    "in",
    "it",
    "and",
    "i",
    "me",
    "we",
    "he",
    "she",
    "they",
}


@dataclass(frozen=True)
class JointQuery:
    voice: str
    topic: str
    face: str
    scene: str

    def needs_motion(self):
        action = dict(self.descriptions()).get("action")
        # A visible presence or a pose can be inspected in one frame. For an
        # event, require a change over time before increasing confidence.
        return bool(
            action and not re.match(r"^(?:appears?|holds?|stands?|sits?)\b", action, re.IGNORECASE)
        )

    def descriptions(self):
        # Keep the tail of long questions. Separate wardrobe, activity and venue
        # so a visually strong background cannot stand in for the action.
        parts = re.split(
            r"\s+(?=(?:hits?|throws?|bowls?|scores?|plays?|makes?|rolls?|runs?|"
            r"walks?|jumps?|holds?|carries|kicks?|picks?|rides?|opens?|enters?|appears?)\b)",
            self.scene,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        tail = parts.pop()
        place = re.split(
            r"\s+(?:at|in|inside)\s+(?=(?:the\s+)?[^,]{1,90}$)",
            tail,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        facets = [("appearance", parts[0].strip(" ,"))] if parts else []
        facet = (
            "appearance"
            if not parts and re.match(r"^(wearing|wears|dressed|in|with)\b", tail, re.IGNORECASE)
            else "action"
        )
        facets.append((facet, place[0]))
        if len(place) > 1:
            facets.append(("place", place[1]))
        return facets


def parse(text: str):
    text = " ".join(unicodedata.normalize("NFKC", text).split()).rstrip(".?!")
    if not text or text[0] in '"“' or len(text) > 4096:
        return None
    parts = _SAYS.split(text, maxsplit=1)
    if len(parts) != 2:
        return None
    voice = _PREFIX.sub("", parts[0], count=1).strip(" ,")
    # A clause ending in "while" (e.g. "holding a cup while talking
    # about trains") describes an action, not a speaker selector.
    if re.search(r"\b(?:while|and|as|when)$", voice, re.IGNORECASE):
        return None
    clause = _NEXT.search(parts[1])
    if not clause or not voice or len(voice) > 64 or len(voice.split()) > 5:
        return None
    topic = parts[1][: clause.start()].strip(" ,")
    if not topic or not tokens(topic):
        return None
    if re.search(
        r"\b(?:never|without|not|nobody|no|before|after|then|neither)\b", text, re.IGNORECASE
    ):
        raise ValueError("Compound query requires simultaneous positive evidence")
    scene = re.sub(r"^(is|was)\s+", "", clause["visual"], flags=re.IGNORECASE)
    if len(scene) > 420 or len(clause["face"]) > 64:
        raise ValueError("Narrow the requested scene")
    return JointQuery(voice, topic, clause["face"], scene)


def selector(value, kind):
    if re.match(r"^(?:face|voice|speaker)\s+named\b", value, flags=re.IGNORECASE) and (
        value.lower().startswith("face") != (kind == "face")
    ):
        raise ValueError("Wrong role")
    value = re.sub(r"^(?:face|voice|speaker)\s+named\s+", "", value, flags=re.IGNORECASE)
    found = reference(value, kind)
    if found:
        if found[0] != kind or found[2]:
            raise ValueError("Wrong track type")
        return found[1]
    return value


def tokens(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())

    def stem(word):
        for suffix in ("ing", "ed", "s"):
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                base = word[: -len(suffix)]
                if suffix != "s" and base[-1] == base[-2]:
                    base = base[:-1]
                return base
        return word

    return {stem(w) for w in words if w not in _STOP}


def topic_matches(topic, sentence):
    if topic.startswith(('"', "“")):
        return topic.strip('"“”').casefold() in sentence.casefold()
    return tokens(topic) <= tokens(sentence)
