"""Second pass over authorized moments. Never join or infer additional evidence."""

import asyncio
import logging
import math
import re
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from statistics import median

import yaml

from indexer.db.session import settings
from indexer.providers import local
from indexer.search.explain import Rerank, combined_basis
from indexer.telemetry import elapsed, emit

# Event selectors and person labels are discrete matches. The English text
# encoder should never interpret a person's name as evidence of their actions.
CONTENT = {"ocr", "object", "sound"}
EVENTS = CONTENT | {"face", "voice", "mask"}
FACETS = {"appearance", "action", "place"}


@lru_cache
def window_size():
    profile = yaml.safe_load(Path("profiles", settings.profile + ".yaml").read_bytes())
    return max(1, min(20, int(profile["rerank_limit"])))


def terms(text):
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def passage(hit):
    parts = [
        signal["text"]
        for kind, signal in hit.get("matches", {}).items()
        if kind in CONTENT and signal.get("text")
    ]
    if hit.get("excerpt"):
        parts.append(hit["excerpt"])
    return " ".join(" ".join(parts).split())[:1024]


def compatible(text):
    # MS MARCO is English. Preserve native rankings for other scripts. A Latin
    # script alone does not establish the language, so also honor language tags.
    return any(c.isalpha() for c in text) and all(not c.isalpha() or c.isascii() for c in text)


async def cross_scores(query, rows, language):
    scores: dict[int, float] = {}
    if (language or "und").split("-")[0].lower() not in ("en", "eng", "und") or not compatible(
        query
    ):
        emit("provider.fallback", logging.DEBUG, provider="reranker", reason="language")
        return scores
    if not local.enabled("reranker"):
        emit("provider.fallback", logging.DEBUG, provider="reranker", reason="disabled")
        return scores
    unique: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        text = passage(row)
        if compatible(text) and (row.get("language") or "und").split("-")[0].lower() in (
            "en",
            "eng",
            "und",
        ):
            unique.setdefault(text, []).append(index)
    if not unique:
        emit("provider.fallback", logging.DEBUG, provider="reranker", reason="no_text")
        return scores
    try:
        async with asyncio.timeout(2):
            values = await local.rank(
                {"channel": "reranker", "query": query[:420], "passages": list(unique)},
                range(len(unique)),
            )
        if len(values) != len(unique) or not all(math.isfinite(v) for v in values):
            emit("provider.fallback", logging.WARNING, provider="reranker", reason="invalid")
            return {}
        for indices, value in zip(unique.values(), values, strict=True):
            for index in indices:
                scores[index] = value
    except (TimeoutError, RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
        emit(
            "provider.fallback",
            logging.WARNING,
            provider="reranker",
            error=exc,
            reason="timeout" if isinstance(exc, TimeoutError) else "unavailable",
        )
        # Encoder failures degrade to local measured signals, never empty results.
        return {}
    return scores


def collect(query, hit, peak, logit, position) -> Rerank:
    matches = hit.get("matches", {})
    base = hit.get("rank_score", 1.0) / peak
    words = terms(query)
    coverage = len(words & terms(passage(hit))) / max(1, len(words))

    # Channel ranks avoid comparing an image cosine with a detector's confidence.
    # An absent or non-positive signal cannot lift a result.
    def strength(kind):
        match = matches.get(kind)
        if not match or match["score"] <= 0:
            return 0.0
        return 1 / math.sqrt(match.get("rank", 1))

    visual = strength("frame")
    event = max(map(strength, EVENTS))
    semantic = strength("transcript")
    text = max(coverage, semantic)
    if logit is not None:
        # A monotone bounded transform of the model logit, never a probability.
        # Keep large positive logits distinguishable instead of saturating
        # plausible topic mentions and direct answers at almost the same value.
        neural = max(0.0, min(1.0, 0.5 + logit / 24))
        text = 0.80 * neural + 0.20 * text
    # A caption is optional. Reward the strongest channel and independent
    # corroboration, without counting keyword and dense caption matches twice.
    first, second, _ = sorted((visual, event, text), reverse=True)
    score = 0.30 * base + 0.50 * first + 0.20 * second
    detail: Rerank = {
        "method": "minilm" if logit is not None else "signals",
        "prior": position,
        "score": round(score, 6),
        "coverage": round(coverage, 4),
    }
    if logit is not None:
        detail["logit"] = round(logit, 4)
    return detail


def relative_strength(head):
    """Compare similarity with other moments in the same modality and query.

    A coincident caption gets two reciprocal-rank votes even when neither
    score stands out. Reserve part of the tie-break for the strongest lift
    above each channel's own median. Never compare raw cosines across models.
    """
    rows = [hit.get("matches", {}) for hit in head]
    baseline = {}
    for kind in ("frame", "transcript"):
        values = [m[kind]["score"] for m in rows if kind in m]
        if len(values) < 4:
            return []
        baseline[kind] = max(0, median(values))

    def lift(matches, kind):
        signal = matches.get(kind)
        if not signal or signal["score"] <= 0:
            return 0.0
        return max(0.0, 1 - baseline[kind] / signal["score"]) / math.sqrt(signal.get("rank", 1))

    return [max(lift(m, "frame"), lift(m, "transcript")) for m in rows]


async def rerank(query, rows, *, language=None, limit=20):
    if not rows:
        return rows
    start = time.perf_counter()
    head = rows[: window_size()]
    cross = await cross_scores(query, head, language)
    lifts = [] if cross else relative_strength(head)
    peak = max(hit.get("rank_score", 1.0) for hit in head) or 1.0
    for i, hit in enumerate(head):
        detail = collect(query, hit, peak, cross.get(i), i + 1)
        if lifts and hit["explanation"].get("confidence") == 1:
            detail["score"] = round(0.65 * detail["score"] + 0.35 * lifts[i], 6)
        hit["explanation"]["rerank"] = detail
    head.sort(key=lambda hit: -hit["explanation"]["rerank"]["score"])
    # Keep a standalone visual result on a mixed page even if the text list is
    # dense. A best-match request (limit=1) always gets the reranker winner.
    if 2 <= limit < len(head) and not any(
        set(hit.get("matches", {})) == {"frame"} for hit in head[:limit]
    ):
        for i in range(limit, len(head)):
            if set(head[i].get("matches", {})) == {"frame"}:
                head.insert(limit - 1, head.pop(i))
                break
    emit(
        "search.reranked",
        candidates=len(head),
        neural=len(cross),
        changed=sum(row["explanation"]["rerank"]["prior"] != i for i, row in enumerate(head, 1)),
        elapsed_ms=elapsed(start),
    )

    # Restore evidence precedence after scoring and visual diversity promotion.
    # Include candidates beyond the bounded second pass before applying a limit.
    def confidence(hit):
        level = hit["explanation"].get("confidence")
        return level if level is not None else combined_basis(hit.get("matches", {}))[0]

    return sorted(head + rows[len(head) :], key=confidence, reverse=True)


def balance(rows):
    """Let the weakest requested visual facet break near ties before suppression."""
    if not rows:
        return
    peak = rows[0]["rank_score"]
    for i, row in enumerate(rows, 1):
        info = row["explanation"]
        ranks = [s["rank"] for s in info["signals"] if s["channel"] in FACETS]
        weakest = max(ranks, default=1)
        score = 0.7 * row["rank_score"] / peak + 0.3 / math.sqrt(weakest)
        info["rerank"] = Rerank(
            method="facets", prior=i, score=round(score, 6), weakest_rank=weakest
        )
    rows.sort(key=lambda row: -row["explanation"]["rerank"]["score"])
