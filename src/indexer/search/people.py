"""Resolve a query subject against reviewed labels without linking identities."""

import re
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise

from indexer.search.compound import tokens
from indexer.search.parse import QUOTE, parse_subtitles

ROLES = frozenset({"face", "voice"})
_EXCLUDED = re.compile(r"\b(?:not|never|without|before|after|then|except)\b", re.IGNORECASE)
_PREFIX = re.compile(
    r"^(?:(?:can you |could you |please )?(?:show|find|play|get|locate|give)(?: me)? )?"
    r"(?:(?:all |the |a )?(?:clips?|videos?|moments?|scenes?|segments?) (?:of |with |where )?)?"
    r"(?:(?:(?:at )?what time|when|where|what) )?(?:(?:can i see|do|does|did|is|was|are|were) )?",
    re.IGNORECASE,
)
_VOICE = (
    r"(?:speak(?:s|ing)?|spoke|talk(?:s|ing|ed)?|say(?:s|ing)?|said|"
    r"mention(?:s|ed|ing)?|discuss(?:es|ing|ed)?|sing(?:s|ing)?)"
)
_VISIBLE = r"(?:on[- ](?:screen|camera)|visible|appear(?:s|ing)?|in (?:the )?frame)"
# Find grammatical boundaries only. The model decides what the predicate means.
_ACTION = r"(?:(?-i:[a-z]{3,}(?:ing|ed|s))|in a|in an)"
_PREDICATE = re.compile(
    rf" (?:is |was |are |were )?(?:both )?(?P<phrase>(?:{_VOICE}|{_VISIBLE}|{_ACTION})\b.*)$",
    re.IGNORECASE,
)
# For less common activities require a complement. A trailing surname
# such as Fleming alone is not evidence of an action.
_PAIR_ACTIVITY = re.compile(
    r" (?:(?:are |were )(?:both )?|both |(?=[a-z]{3,}ing .+)|"
    r"(?=[a-z]+ (?:a|an|the|their|each|some) ))(?P<phrase>.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Person:
    label: str
    required: frozenset[str] = frozenset()
    topic: str = ""
    visual: str = ""
    quoted: bool = False
    pair: tuple[str, str] | None = None
    resolved_face: bool = False

    def accepts(self, event):
        if self.topic and event["kind"] == "voice" and event.get("overlap"):
            # A caption during overlapping speech cannot identify which voice said it.
            return False
        if self.pair:
            return event["kind"] == "face" and [
                face["text"].casefold() for face in event.get("faces", ())
            ] == [name.casefold() for name in self.pair]
        return event["kind"] in ROLES and event["label"].casefold() == self.label.casefold()


@dataclass(frozen=True)
class Mentions:
    text: str
    names: tuple[str, ...]

    def subject(self, decision):
        """Only bind labels discovered under the caller's scope, never model strings."""
        if not self.names:
            return None
        visual = decision.visual if decision else ""
        topic = decision.speech if decision else ""
        if len(self.names) == 2:
            first, second = self.names
            return Person(
                f"{first} and {second}",
                frozenset({"face"}),
                topic=topic,
                visual=visual,
                pair=(first, second),
            )
        roles = set()
        if visual or (decision and decision.role in ("face", "both")):
            roles.add("face")
        if topic or (decision and decision.role in ("voice", "both")):
            roles.add("voice")
        return Person(
            self.names[0],
            frozenset(roles),
            topic=topic,
            visual=visual,
            resolved_face=bool(visual and "voice" not in roles),
        )


def label_forms(word):
    """Preserve the spelling inside an alias, including hyphens and apostrophes."""
    yield word, ""
    end = len(word)
    while end and unicodedata.category(word[end - 1]).startswith("P"):
        end -= 1
    if 0 < end < len(word):
        yield word[:end], word[end:]
    if end > 2 and word[end - 2 : end].casefold() in ("'s", "’s"):
        yield word[: end - 2], word[end - 2 :]


def label_heads(words):
    return {head.lower() for word in words for head, _ in label_forms(word)}


def mask_mentions(words, labels):
    """Replace exact scoped labels and unique first words, in any position."""
    names: list[str] = []
    masked: list[str] = []
    i = 0
    while i < len(words):
        choices = set()
        for head, suffix in label_forms(words[i]):
            choices = labels.get(head.lower(), set())
            if choices:
                break
        if not choices:
            masked.append(words[i])
            i += 1
            continue
        exact = []
        for label in choices:
            candidate = " ".join(words[i : i + len(label.split())])
            for spelling, ending in label_forms(candidate):
                if spelling.lower() == label:
                    exact.append((label, ending))
                    break
        if exact:
            name, suffix = max(exact, key=lambda item: len(item[0]))
            i += len(name.split())
        elif len(choices) == 1:
            name = next(iter(choices))
            i += 1
        else:
            raise ValueError("Use the full reviewed label for this search")
        if name not in names:
            names.append(name)
        if len(names) > 2:
            raise ValueError("Search for at most two reviewed labels at a time")
        masked.append(f"PERSON_{names.index(name) + 1}{suffix}")
    return Mentions(" ".join(masked), tuple(names))


def visual_pair(name: str, scene: str) -> Person | None:
    """A shared visual predicate binds two labels. Leave other conjunctions intact."""
    parts = re.split(r" (?:and|&) ", name, flags=re.IGNORECASE)
    # An extra conjunction can split a two-word label. Keep all four
    # tokens and require two exact reviewed labels at the same tick.
    if len(parts) == 3 and [len(part.split()) for part in parts] == [1, 1, 2]:
        parts = [f"{parts[0]} {parts[1]}", parts[2]]
        name = " and ".join(parts)
    if len(parts) != 2 or parts[0].casefold() == parts[1].casefold():
        return None
    if any(
        not part or len(part) > 64 or re.match(r"^(?:a|an|the|two|some) ", part, re.IGNORECASE)
        for part in parts
    ):
        return None
    return Person(name, frozenset({"face"}), visual=scene, pair=(parts[0], parts[1]))


def name_list(text: str) -> list[str]:
    """Recognize short label lists, excluding ordinary clauses and descriptions."""
    parts = re.split(r" (?:and|&) ", text, flags=re.IGNORECASE)
    if len(parts) < 2 or any(
        len(part) > 64 or not re.fullmatch(r"[^\W\d_][\w.'’\-]*(?: [^\W\d_][\w.'’\-]*){0,3}", part)
        for part in parts
    ):
        return []
    if re.search(
        r"\b(?:a|an|the|two|some|with|at|in|of|on|by|from|to|is|was|are|were|while)\b",
        text,
        re.IGNORECASE,
    ):
        return []
    if any(re.match(rf"(?:{_ACTION}|{_VOICE})\b .", part, re.IGNORECASE) for part in parts):
        return []
    return parts


def caption_scene(text: str):
    """Separate a literal caption before resolving any labels in its scene."""
    if re.search('["“”]', text):
        try:
            lookup = parse_subtitles(text)
        except ValueError:
            return None
        if lookup.visual:
            return lookup.visual, lookup.text
    return None


def leading_pair(query: str, subject: Person | None):
    """Find potential label heads when the verb boundary is uncertain."""
    if subject and (
        subject.quoted
        or (subject.pair and " " not in subject.pair[1])
        or (not subject.pair and subject.required)
    ):
        return None
    if re.search('["“”]', query) or _EXCLUDED.search(query):
        return None
    text = " ".join(unicodedata.normalize("NFC", query).split()).rstrip("?!.,")
    parts = re.split(
        r" (?:and|&) ", _PREFIX.sub("", text, count=1), maxsplit=1, flags=re.IGNORECASE
    )
    if len(parts) != 2 or " " not in parts[1]:
        return None
    first, tail = parts
    if subject and subject.pair and subject.pair[0] != first:
        return None  # A conjunction inside a full label was already normalized.
    if not name_list(first + " and " + tail.split()[0]):
        return None
    return first, tail


def bind_activity(first, tail, found, subject):
    """Use complete label prefixes. Never discard an apparent surname as an action."""
    word = tail.split()[0]
    labels = found.get(word.lower(), set())
    if not labels or first.split()[0].lower() not in found:
        return None
    words = tail.split()
    length = max(
        (len(label.split()) for label in labels if (tail.lower() + " ").startswith(label + " ")),
        default=1,
    )
    name, scene = " ".join(words[:length]), " ".join(words[length:])
    if not scene or (subject and subject.pair and subject.pair[1].lower() == name.lower()):
        return None
    # A second word might be an unreviewed surname. Require a grammatical
    # boundary before splitting a label that the original parse treated as whole.
    if (
        not re.search(
            r"(?:^[a-z]{3,}ing$|\b(?:while|together|at|in|on|by|from|to|with|under|near|into)\b)",
            scene,
        )
        or scene.split()[0].istitle()
    ):
        return None
    if subject and subject.pair and subject.visual:
        extra = subject.pair[1].split()[length:]
        # A plural object can look like a finite verb. Keep it with the
        # preceding word instead of treating that word as a surname.
        if (
            len(extra) == 1
            and not extra[0].endswith("ing")
            and not subject.visual.split()[0].endswith("s")
        ):
            return None
    return visual_pair(f"{first} and {name}", scene)


def parse(query: str) -> Person | None:
    """Resolve reviewed labels in scope. Explicit co-appearance must never fall back."""
    text = query.strip().rstrip("?!.,")
    if not re.search('["“”]', text):
        text = " ".join(unicodedata.normalize("NFC", text).split())
    if not text or _EXCLUDED.search(text):
        return None
    body = _PREFIX.sub("", text, count=1)
    if re.search('["“”]', body):
        quote = re.fullmatch(
            rf'([^"“”]{{1,64}}?) (?:is |was )?{_VOICE} {QUOTE}', body, re.IGNORECASE
        )
        if quote:
            phrase = quote[2] or quote[3]
            if phrase.strip():
                return Person(quote[1], frozenset({"voice"}), topic=phrase, quoted=True)
        return None
    if prefix := re.fullmatch(r"(face|voice|audio) of (.{1,64})", body, re.IGNORECASE):
        return Person(prefix[2], frozenset({"face" if prefix[1].lower() == "face" else "voice"}))
    if role := re.fullmatch(
        r"(.{1,64}?)(?:['’]s)? (face|voice|audio)(?: and (face|voice|audio))?", body, re.IGNORECASE
    ):
        return Person(
            role[1],
            frozenset("face" if k.lower() == "face" else "voice" for k in role.groups()[1:] if k),
        )
    predicate = _PREDICATE.search(body)
    if predicate and re.search(r"(?: and| &)$", body[: predicate.start()], re.IGNORECASE):
        predicate = None
    # Prefer an explicit shared clause over a later, familiar verb. Retain
    # the entire activity, including its objects, attributes and setting.
    activity = _PAIR_ACTIVITY.search(body)
    if (
        activity
        and (not predicate or activity.start() < predicate.start())
        and not re.fullmatch("together", activity["phrase"], re.IGNORECASE)
        and (pair := visual_pair(body[: activity.start()], activity["phrase"]))
    ):
        return pair
    name = body[: predicate.start()] if predicate else body
    if predicate and not re.match(rf"{_VOICE}\b", predicate["phrase"], re.IGNORECASE):
        scene = predicate["phrase"]
        if re.fullmatch(_VISIBLE, scene, re.IGNORECASE):
            scene = ""
        if pair := visual_pair(name, scene):
            return pair
    if (together := re.fullmatch(r"(.+?)(?: are| were)? together", body, re.IGNORECASE)) and (
        pair := visual_pair(together[1], "")
    ):
        return pair
    if (
        not name
        or len(name) > 64
        or re.search(r"\b(?:while|and|as|about|with|or)$", name, re.IGNORECASE)
    ):
        return None
    if not predicate:
        parts = name_list(name)
        if (
            parts
            and (any(" " in p for p in parts) or all(p.istitle() for p in parts))
            and (pair := visual_pair(name, ""))
        ):
            return pair
        return Person(name, frozenset({"face"}) if "can i see " in text.casefold() else frozenset())
    required = set()
    topic = visual = ""
    phrase = re.sub(
        rf" (and|while) {re.escape(name)} (?:is |was )?(?=(?:{_VOICE}|{_VISIBLE}|{_ACTION})\b)",
        r" \1 ",
        predicate["phrase"],
        flags=re.IGNORECASE,
    )
    if visible := re.search(rf"(?:^| )(?:and |while )?{_VISIBLE}\b", phrase, re.IGNORECASE):
        required.add("face")
        phrase = (phrase[: visible.start()] + " " + phrase[visible.end() :]).strip()
        phrase = re.sub(r"^(?:while|and) ", "", phrase, flags=re.IGNORECASE)
    for part in re.split(
        rf" (?:while|and) (?=(?:{_VOICE}|{_ACTION})\b)", phrase, flags=re.IGNORECASE
    ):
        if spoken := re.match(rf"{_VOICE}\b(?: about| of)?\s*", part, re.IGNORECASE):
            required.add("voice")
            words = part[spoken.end() :].strip()
            if words:
                topic = " and ".join(filter(None, (topic, words)))
        elif part:
            required.add("face")
            visual = " and ".join(filter(None, (visual, part)))
    return Person(name, frozenset(required), topic, visual)


class _Intervals:
    """Search by time, then restore input order for stable ranking of tied evidence."""

    def __init__(self, intervals):
        self.rows = [(a, b, i, row) for i, (a, b, row) in enumerate(intervals)]
        # Chronological captions and turns usually have monotone endpoints.
        # In that case every matching interval occupies one contiguous range.
        self.starts = None
        if all(a[0] <= b[0] and a[1] <= b[1] for a, b in pairwise(self.rows)):
            self.starts = [a for a, _, _, _ in self.rows]
            self.latest = [b for _, b, _, _ in self.rows]
            return
        self.rows.sort()
        # Each midpoint holds the latest end in its subtree. A long turn can
        # overlap many short turns without making us revisit every earlier turn.
        self.latest = [b for _, b, _, _ in self.rows]
        self._build(0, len(self.rows))

    def _build(self, lo, hi):
        mid = (lo + hi) // 2
        if lo < mid:
            self.latest[mid] = max(self.latest[mid], self._build(lo, mid))
        if mid + 1 < hi:
            self.latest[mid] = max(self.latest[mid], self._build(mid + 1, hi))
        return self.latest[mid]

    def intersect(self, start, end):
        if self.starts is not None:
            for i in range(bisect_right(self.latest, start), bisect_left(self.starts, end)):
                a, b, _, row = self.rows[i]
                left, right = max(start, a), min(end, b)
                if left < right:
                    yield left, right, row
            return
        found = []
        pending = [(0, len(self.rows))]
        while pending:
            lo, hi = pending.pop()
            mid = (lo + hi) // 2
            if self.latest[mid] <= start or self.rows[lo][0] >= end:
                continue
            a, b, i, row = self.rows[mid]
            left, right = max(start, a), min(end, b)
            if left < right:
                found.append((i, left, right, row))
            if lo < mid:
                pending.append((lo, mid))
            if mid + 1 < hi and a < end:
                pending.append((mid + 1, hi))
        found.sort()
        for _, left, right, row in found:
            yield left, right, row


def spans(person, events):
    """Prefer simultaneous support, and preserve separate appearances and turns."""
    named = [e for e in events if person.accepts(e)]
    # A single requested role owns its full interval. Only intersect for
    # explicit joint evidence or the preferred co-occurrence of a bare name.
    if not person.required or person.required == ROLES:
        faces = [e for e in named if e["kind"] == "face"]
        if faces:
            voices = _Intervals(
                (e["start_ms"], e["end_ms"], e) for e in named if e["kind"] == "voice"
            )
            for face in faces:
                for start, end, voice in voices.intersect(face["start_ms"], face["end_ms"]):
                    yield start, end, (face, voice)
    if person.required != ROLES:
        for event in named:
            if person.required <= {event["kind"]}:
                yield event["start_ms"], event["end_ms"], (event,)


def windows(person, events, cues, *, semantic=None, related=None):
    """Bind speech to the overlapping part of a current matching caption."""
    if not person.topic:
        for start, end, tracks in spans(person, events):
            yield start, end, tracks, None
        return

    def matching():
        words = tokens(person.topic) if not person.quoted else set()
        for cue in cues:
            if person.quoted:
                found = person.topic in cue.text
            elif words:
                found = words <= tokens(cue.text)
            else:
                found = person.topic.casefold() in cue.text.casefold()
            if found:
                yield cue.start_ms, cue.end_ms, cue
            elif (
                not person.quoted
                and "voice" in person.required
                and semantic
                and semantic.get(cue.id, 0) > 0
                and related is not None
            ):
                # Bind the model's candidate to the same current turn as a literal hit.
                related.add(cue.id)
                yield cue.start_ms, cue.end_ms, cue

    captions = _Intervals(matching())
    for start, end, tracks in spans(person, events):
        for left, right, cue in captions.intersect(start, end):
            yield left, right, tracks, cue
