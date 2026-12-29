"""Bounded retrieval plans and evidence checks. All model output is untrusted."""

import json
import re
from typing import Literal, cast

from pydantic import ValidationError

from indexer.domain.types import Contract
from indexer.providers.prompts import action_v1, answer_v2, motion_v2
from indexer.providers.prompts import rag_v1 as tasks
from indexer.providers.prompts.scene_v1 import Intent
from indexer.search import explain, motion
from indexer.search.evidence import WORD, eligible, normalized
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
    check = tasks.VERIFY if selected.get("image") else answer_v2.CHECK
    verdict = await model.predict(check, packet(question=question, answer=answer), [selected], 24)
    return tasks.Verdict.model_validate_json(verdict).supported


async def evaluate_action(model, scene, entries, declined, *, prompts=action_v1):
    """Keep each clip separate. The model cannot choose an ID or a timestamp."""

    async def predict(schema, task, payload, images, limit):
        raw = await model.predict(task, payload, images, limit)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            if prompts is not motion_v2:
                raise
            # Only schema error codes may return to the model. Keep the same
            # evidence and deadline, and never retry a valid refusal.
            codes = sorted({error["type"] for error in exc.errors(include_input=False)})
            instruction = task + "\nValidation errors: " + ", ".join(codes) + motion_v2.RETRY
            raw = await model.predict(instruction, payload, images, limit)
            return schema.model_validate_json(raw)

    for entry in entries:
        images = entry["images"]
        if len(images) != 3 or not all(images):
            continue
        evidence = [
            {"id": i, "channel": "frame", "image": image} for i, image in enumerate(images, 1)
        ]
        match = await predict(tasks.Picture, prompts.DESCRIBE, packet(scene=scene), evidence, 86)
        answer = match.description.strip()
        if (
            match.match
            and answer
            and not unsafe_answer(answer, True)
            and not (prompts is motion_v2 and motion.contradicts(scene, images))
        ):
            verdict = await predict(
                tasks.Verdict, prompts.VERIFY, packet(scene=scene, answer=answer), evidence, 24
            )
            if verdict.supported:
                return entry["id"], answer
        declined.add(entry["id"])
    return None


async def evaluate(model, question, entries, scene=None, *, declined=None, issues=None):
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
    entries = eligible(question, entries, issues)
    if not entries:
        return None
    # A bare ID is unambiguous only for one surviving text source. When there
    # are alternatives, demand a quotation and check it against the chosen ID.
    single = len(entries) == 1 and not entries[0].get("image")
    raw = await model.predict(
        answer_v2.selection(entries[0]["id"], single), packet(question=question), entries
    )
    schema = answer_v2.SELECTION if single else tasks.SELECTION
    result = schema.validate_json(raw)
    if isinstance(result, tasks.Unknown):
        return None
    selected = next((item for item in entries if item["id"] == result.id), None)
    if selected is None:
        return None
    answer = selected["text"] if isinstance(result, answer_v2.Pointer) else result.answer.strip()
    if not answer or unsafe_answer(answer, selected.get("image")):
        return None
    if not selected.get("image") and answer not in selected.get("text", ""):
        # A selector can copy the right sentence with the wrong in-packet ID.
        # Resolve only a unique, complete verbatim cue. Never use fuzzy text
        # or transfer a frame claim to another source.
        candidates = [
            item for item in entries if not item.get("image") and item.get("text") == answer
        ]
        selected = candidates[0] if len(candidates) == 1 else None
    if selected:
        # A substring can omit a qualifier. Verify exactly what we will return.
        delivered = answer if selected.get("image") else selected["text"]
        if not selected.get("image") and not names_present(question, delivered):
            return None
        if await supported(model, question, selected, delivered):
            return selected["id"], delivered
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


def names_present(question: str, text: str) -> bool:
    """Protect named subjects of sentence-case factual questions from near matches."""
    if not re.match(r"^(?:what|where|when|which|how)\b", question, re.IGNORECASE):
        return True
    words = WORD.findall(question)[1:]
    if not any(word.islower() for word in words):
        return True
    names = {normalized(w) for w in words if w[0].isupper()} - STOP
    return not names or names.issubset(WORD.findall(normalized(text)))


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


def interpreted_plan(question: str, decision: Intent | None):
    if (
        decision
        and decision.kind in ("motion", "appearance")
        and not (decision.sound or decision.speech or decision.screen)
    ):
        return Plan(tool="visual", query=decision.visual or question)
    if decision and decision.speech and not (decision.visual or decision.screen or decision.sound):
        return Plan(tool="caption", query=decision.speech)
    return Plan(tool="hybrid", query=question)


def needs_clarification(text: str):
    """A reduced search phrase cannot establish absence, identity, order or counts."""
    return re.search(
        r"\b(who|whose|identify|identity|never|nobody|without|absent|not|except|first|last|always|every|how many|how often|before|after|then|during|no|none|neither)\b",
        text,
        re.IGNORECASE,
    )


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
    if re.search(r'["“”]', text) or needs_clarification(text):
        return clarify
    if len(text) > 512:
        return clarify
    if scope != "visual" and lookup.kind == "terms" and lookup.text != text:
        return Plan(tool="caption", query=lookup.text) if len(lookup.text) <= 160 else clarify
    # Keep simultaneous visual conditions together through verification.
    # A still image cannot prove a sound, a speaker or temporal ordering.
    if len(text) <= 420 and scope == "visual":
        # Use the same full scene description as Fast. Removing articles and
        # prepositions can change both the visual embedding and the request.
        return Plan(tool="visual", query=text)
    if re.search(r"\bwhile\b", text, re.IGNORECASE):
        return clarify
    subject = " ".join(tokens(text)) if text.isascii() else text
    focused = subject if 0 < len(subject) <= 160 else text
    if len(focused) > 160:
        return clarify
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
    # Keep distinct timestamps available while giving new text a chance to
    # fit in the verifier's context. Never collapse distinct frame evidence.
    repeats = set()
    captions = set()
    for key in chosen:
        item = records[key]
        if item["channel"] == "subtitle" and item.get("excerpt"):
            cue = item["video_id"], normalized(item["excerpt"])
            if cue in captions:
                repeats.add(key)
            captions.add(cue)
    chosen.sort(key=repeats.__contains__)
    if weights and "retry" in origins:
        # Reserve verification slots for new evidence even if the original
        # list filled the window. Retain explicit rejections at the end.
        fresh = [k for k in chosen if all(v["source"] == "retry" for v in votes[k])][:3]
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
