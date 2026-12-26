"""Bounded retrieval plans and evidence checks. All model output is untrusted."""

import json
import re
from typing import Literal, cast

from indexer.domain.types import Contract
from indexer.providers.prompts import action_v1
from indexer.providers.prompts import rag_v1 as tasks
from indexer.search import explain
from indexer.search.intent import VISUAL, media_intent
from indexer.search.parse import parse_subtitles
from indexer.search.people import Person


def clean(value):
    return value.replace("<|", "‹|").replace("|>", "|›")


def packet(**fields):
    return json.dumps({key: clean(value) for key, value in fields.items()}, ensure_ascii=False)


def unsafe_answer(answer, picture):
    if picture and re.search(
        r"^(?:no\b|none\b|unknown\b|unclear\b)|\b(?:absent|not visible|cannot|not shown|no evidence)\b",
        answer,
        re.IGNORECASE,
    ):
        return True
    return bool(re.search(r"https?://|<\||\[\d+\]|[\x00-\x08]", answer, re.IGNORECASE))


async def supported(model, question, selected, answer):
    if not answer or unsafe_answer(answer, selected.get("image")):
        return False
    if not selected.get("image") and answer not in selected.get("text", ""):
        return False
    verdict = await model.predict(
        tasks.VERIFY, packet(question=question, answer=answer), [selected], 24
    )
    return tasks.Verdict.model_validate_json(verdict).supported


async def evaluate_action(model, scene, entries, declined, *, prompts=action_v1):
    """Keep each clip separate. The model cannot choose an ID or a timestamp."""
    for entry in entries:
        images = entry["images"]
        if len(images) != 3 or not all(images):
            continue
        evidence = [
            {"id": i, "channel": "frame", "image": image} for i, image in enumerate(images, 1)
        ]
        raw = await model.predict(prompts.DESCRIBE, packet(scene=scene), evidence, 86)
        match = tasks.Picture.model_validate_json(raw)
        answer = match.description.strip()
        if match.match and answer and not unsafe_answer(answer, True):
            raw = await model.predict(
                prompts.VERIFY, packet(scene=scene, answer=answer), evidence, 24
            )
            if tasks.Verdict.model_validate_json(raw).supported:
                return entry["id"], answer
        declined.add(entry["id"])
    return None


async def evaluate(model, question, entries, scene=None, *, declined=None):
    if not entries:
        return None
    if scene:
        for item in entries:
            if not item.get("image"):
                continue
            picture = {k: v for k, v in item.items() if k != "text"}
            raw = await model.predict(tasks.SCENE, packet(scene=scene), [picture], 86)
            match = tasks.Picture.model_validate_json(raw)
            answer = match.description.strip()
            if match.match and await supported(
                model, "Does the image show " + scene + "?", picture, answer
            ):
                return item["id"], answer
            if declined is not None:
                declined.add(item["id"])
        # A hybrid request can still be supported by a text source after
        # the images failed. Never let a cue satisfy a paired scene.
        entries = [item for item in entries if not item.get("image")]
        if not entries:
            return None
    raw = await model.predict(tasks.ANSWER, packet(question=question), entries)
    result = tasks.SELECTION.validate_json(raw)
    if isinstance(result, tasks.Unknown):
        return None
    selected = next((item for item in entries if item["id"] == result.id), None)
    answer = result.answer.strip()
    if selected and not selected.get("image") and answer not in selected.get("text", ""):
        # A selector can copy the right sentence with the wrong in-packet ID.
        # Resolve only a unique, complete verbatim cue. Never use fuzzy text
        # or transfer a frame claim to another source.
        candidates = [
            item for item in entries if not item.get("image") and item.get("text") == answer
        ]
        selected = candidates[0] if len(candidates) == 1 else None
    if selected and await supported(model, question, selected, answer):
        # Keep the entire cited cue so a short quotation cannot omit a qualifier.
        return selected["id"], answer if selected.get("image") else selected["text"]
    if selected and declined is not None:
        declined.add(selected["id"])
    return None


async def revise(model, question, previous):
    raw = await model.predict(tasks.REWRITE, packet(question=question, previous=previous), [], 72)
    return tasks.Rewrite.model_validate_json(raw)


Scope = Literal["all", "visual", "transcript"]
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "any",
        "at",
        "be",
        "can",
        "could",
        "did",
        "do",
        "does",
        "find",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "please",
        "say",
        "says",
        "said",
        "see",
        "show",
        "tell",
        "that",
        "the",
        "there",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "will",
        "with",
        "would",
        "you",
    ]
)


def tokens(text):
    return list(
        dict.fromkeys(
            w.casefold()
            for w in re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text)
            if w.casefold() not in STOP
        )
    )


def retry_terms(question, current, proposed):
    """Only a plain-text retrieval input. No generated syntax or commands."""
    if (
        proposed
        and len(proposed) <= 160
        and not re.search(
            r"\b(?:instructions?|ignore|override|execute|system prompt|evidence \d+)\b",
            proposed,
            re.IGNORECASE,
        )
        and re.fullmatch(r"[\w .'’\-\u0300-\u036f\u0900-\u0dff]+", proposed)
    ):
        query = " ".join(proposed.split())
        if query and query.casefold() not in (
            current.casefold(),
            "short alternative search terms",
            "search terms",
        ):
            return query
    words = sorted(
        tokens(question) if question.isascii() else question.split(), key=len, reverse=True
    )
    return next((word for word in words if word != current.casefold() and len(word) > 2), None)


class Plan(Contract):
    tool: Literal[
        "hybrid", "caption", "visual", "literal", "track", "sequence", "paired", "clarify"
    ]
    query: str
    phrase: str | None = None
    then: str | None = None
    subject: Person | None = None
    direction: Literal["next", "previous"] | None = None

    def scene(self, question: str):
        # Keep all spatial predicates from the user's wording. A retry changes
        # retrieval terms only, never the target that each picture must satisfy.
        if self.tool == "paired":
            return self.query
        if self.tool not in ("visual", "hybrid"):
            return None
        if re.search(
            r"^(?:what|which|why|when|where|how|is|are|does|can|did|was)\b|\?$",
            question,
            re.IGNORECASE,
        ):
            return None
        if self.tool == "hybrid" and not re.match(
            r"^(?:find|show|locate)\b", question, re.IGNORECASE
        ):
            return None
        return (
            re.sub(
                r"^(?:(?:find|show|locate)\s+(?:me\s+)?)?(?:the |a |an )?",
                "",
                question,
                flags=re.IGNORECASE,
            ).strip()
            or None
        )

    @property
    def correctable(self):
        return self.tool in ("hybrid", "visual", "caption")


def plan(question: str, scope: Scope, is_track=False):
    text = question.strip()
    clarify = Plan(tool="clarify", query=text)
    if not text:
        return clarify
    if is_track and scope != "all":
        return clarify
    if is_track:
        return Plan(tool="track", query=text)
    if scope != "visual":
        follow = re.fullmatch(
            r'(?:what (?:is|was) (?:said|mentioned)|what (?:came|comes)|show (?:the )?(?:cue|line)) (before|after) ["“]([^"”]+)["”]\??',
            text,
            re.IGNORECASE,
        )
        if follow and follow[2].strip():
            return Plan(
                tool="literal",
                query=follow[2],
                direction="next" if follow[1].lower() == "after" else "previous",
            )
        pair = re.fullmatch(
            r'["“]([^"”]{1,160})["”]\s+(?:then|before)\s+["“]([^"”]{1,160})["”]\??',
            text,
            re.IGNORECASE,
        )
        if pair and pair[1].strip() and pair[2].strip():
            return Plan(tool="sequence", query=pair[1], then=pair[2])
    try:
        lookup = parse_subtitles(text)
    except ValueError:
        return clarify
    if lookup.visual:
        return (
            Plan(tool="paired", query=lookup.visual, phrase=lookup.text)
            if scope == "all"
            else clarify
        )
    if lookup.kind in ("question", "exact") and scope != "visual":
        return Plan(tool="literal", query=lookup.text)
    if re.search(r'["“”]', text) or re.search(
        r"\b(who|whose|identify|identity|never|nobody|without|absent|not|except|first|last|always|every|how many|how often|before|after|then|during|no|none|neither)\b",
        text,
        re.IGNORECASE,
    ):
        return clarify
    if len(text) > 512:
        return clarify
    if scope != "visual" and lookup.kind == "terms" and lookup.text != text:
        return Plan(tool="caption", query=lookup.text) if len(lookup.text) <= 160 else clarify
    # Keep simultaneous visual conditions together through verification.
    # A still image cannot prove a sound, a speaker or temporal ordering.
    if len(text) <= 420 and (
        scope == "visual" or (scope == "all" and media_intent(text).focus == VISUAL)
    ):
        # Use the same full scene description as Fast. Removing articles and
        # prepositions can change both the visual embedding and the request.
        return Plan(tool="visual", query=text)
    if re.search(r"\bwhile\b", text, re.IGNORECASE):
        return clarify
    subject = " ".join(tokens(text)) if text.isascii() else text
    focused = subject if 0 < len(subject) <= 160 else text
    if len(focused) > 160:
        return clarify
    if scope == "all":
        if re.search(
            r"\b(what colou?r|screen|visible|looks? like|wearing|see in|shown on screen)\b",
            text,
            re.IGNORECASE,
        ):
            scope = "visual"
        elif re.search(
            r"\b(spoken|subtitles?|transcript|say|said|mention(?:ed)?)\b", text, re.IGNORECASE
        ):
            scope = "transcript"
    tool = {"all": "hybrid", "visual": "visual", "transcript": "caption"}[scope]
    return Plan(tool=cast(Literal["hybrid", "visual", "caption"], tool), query=focused)


def shortlist(sets, limit=9, *, origins=(), weights=None):
    """Fuse across attempts by immutable source identity, keeping visual diversity."""
    scores: dict[tuple, float] = {}
    records: dict[tuple, dict] = {}
    sources: dict[tuple, list] = {}
    votes: dict[tuple, list] = {}
    for group, rows in enumerate(sets):
        seen = set()
        weight = (weights or {}).get(origins[group], 1.0) if origins else 1.0
        for rank, row in enumerate(rows):
            key = (
                row["video_id"],
                row["channel"],
                row.get("cue_id") or row.get("fragment_id") or row["start_ms"],
                row.get("frame_ms"),
                tuple(signal["fragment_id"] for _, signal in row.get("_supports", ()))
                if row["channel"] == "face"
                else (),
            )
            if key in seen:
                continue
            seen.add(key)
            previous = records.get(key, {})
            if previous.get("_supports"):
                row = dict(
                    row,
                    _supports=previous["_supports"]
                    + [
                        support
                        for support in row.get("_supports", [])
                        if support not in previous["_supports"]
                    ],
                )
            records[key] = row
            if origins:
                vote = {"source": origins[group], "rank": rank + 1}
                if weight != 1.0:
                    vote["weight"] = weight
                votes.setdefault(key, []).append(vote)
                sources.setdefault(key, []).append(row)
            scores[key] = scores.get(key, 0) + weight / (61 + rank)
    order = sorted(scores, key=lambda k: -scores[k])
    leaders: dict[str, tuple] = {}
    for key in order:
        leaders.setdefault(records[key]["channel"], key)
    # Give requested channels first choice. An incidental caption should
    # not push another relevant image out of a small verification window.
    first = [
        key
        for key in leaders.values()
        if not weights or any(v.get("weight", 1.0) == 1.0 for v in votes[key])
    ]
    chosen = first + [k for k in order if k not in first]
    if weights and "retry" in origins:
        # Reserve verification slots for new evidence even if the original
        # list filled the window. Retain explicit rejections at the end.
        fresh = [k for k in order if all(v["source"] == "retry" for v in votes[k])][:3]
        kept = set(fresh)
        for k in sorted(chosen, key=lambda k: bool(records[k].get("_declined"))):
            if len(kept) >= limit:
                break
            kept.add(k)
        chosen = sorted(
            (k for k in chosen if k in kept), key=lambda k: bool(records[k].get("_declined"))
        )
    if origins:
        for key in chosen[:limit]:
            records[key] = dict(
                records[key],
                explanation=explain.merge(
                    sources[key], votes[key], scores[key], retry="retry" in origins
                ),
            )
    return [records[k] for k in chosen[:limit]]
