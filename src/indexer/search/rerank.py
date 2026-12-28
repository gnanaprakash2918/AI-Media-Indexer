"""Second pass over authorized moments. Never join or infer additional evidence."""

import logging
import math
import time
from functools import lru_cache
from pathlib import Path
from statistics import median

import yaml

from indexer.db.session import settings
from indexer.providers import local
from indexer.search.agent import STOP
from indexer.search.evidence import WORD, identifiers, normalized
from indexer.search.explain import Rerank, combined_basis
from indexer.search.fuse import CAPTION_CHANNELS
from indexer.telemetry import elapsed, emit

FACETS = {"appearance", "action", "place"}


@lru_cache
def window_size():
    profile = yaml.safe_load(Path("profiles", settings.profile + ".yaml").read_bytes())
    return max(1, min(20, int(profile["rerank_limit"])))


def words(text):
    tokens = [
        part
        for word in WORD.findall(normalized(text))
        for part in ([word] if any(c.isdigit() for c in word) else word.split("-"))
    ]
    return [w for w in tokens if w not in STOP] or tokens


def query_terms(query):
    terms = words(query)
    return set(terms), " " + " ".join(terms) + " ", identifiers(normalized(query))


def lexical(query, text, prepared=None):
    """Return content coverage, phrase quality and whether the code matches."""
    if not text:
        return 0.0, 0.0, True
    terms, phrase, required = prepared or query_terms(query)
    if not terms:
        return 0.0, 0.0, True
    tokens = words(text)
    coverage = len(terms.intersection(tokens)) / len(terms)
    adjacent = phrase in (" " + " ".join(tokens) + " ")
    return coverage, coverage * (1.0 if adjacent else 0.7), required.issubset(tokens)


def evidence_score(query, hit, *, prepared=None):
    """Bounded match strength, independent of the number of results on this page."""
    info = hit["explanation"]
    if info.get("confidence") == 0:
        return 0.0
    if info.get("metric") == "filter":
        if info.get("reason") == "terms":
            return min(1.0, max(0.0, info["score"]))
        if info.get("signals"):
            return max(0.0, min(1.0, max(s["value"] for s in info["signals"])))
        return min(1.0, max(0.0, info["score"]))
    signals = hit.get("matches", {})
    if not signals:
        signals = {s["channel"]: {"score": s["value"]} for s in info.get("signals", [])}
    _, quality, compatible_id = lexical(query, passage(hit), prepared)
    text = 0.0
    other = 0.0
    for kind, signal in signals.items():
        value = max(0.0, min(1.0, signal["score"]))
        weight = signal.get("weight", 1.0)
        if kind in CAPTION_CHANNELS:
            # BM25 is unbounded. Use observed word coverage for its strength.
            if kind == "bm25":
                value = quality
            text = max(text, weight * max(value, quality))
        else:
            other = max(other, weight * value)
    if not compatible_id:
        text *= 0.2
    if not signals:
        if info.get("metric") == "fusion":
            return quality if compatible_id else quality * 0.2
        return max(0.0, min(1.0, info.get("score", 0.0)))
    return min(1.0, max(text, other) + 0.2 * min(text, other) * (1 - max(text, other)))


def passage(hit):
    # Labels, including reviewed names, are separate evidence. Feeding them
    # into the caption scorer would manufacture a second text match.
    return " ".join((hit.get("excerpt") or "").split())


def model_passage(text, query, prepared):
    """Score the entire cue lexically, then send one relevant span to MiniLM."""
    if len(text) <= 1024:
        return text
    # Overlap more than the maximum question length. Preserve context on
    # both sides when the match falls near the end of a long cue.
    end = len(text) - 1024
    spans = (text[min(i, end) : min(i, end) + 1024] for i in range(0, end + 512, 512))
    return max(spans, key=lambda s: lexical(query, s, prepared)[1])


def compatible(text):
    # MS MARCO is English. Preserve native rankings for other scripts. A Latin
    # script alone does not establish the language, so also honor language tags.
    return any(c.isalpha() for c in text) and all(not c.isalpha() or c.isascii() for c in text)


async def cross_scores(query, rows, language):
    scores: dict[int, float] = {}
    if len(query) > 420:
        # Keep the complete lexical and embedding scores when the optional
        # cross-encoder cannot consider all of the requested conditions.
        return scores
    if (language or "und").split("-")[0].lower() not in ("en", "eng", "und") or not compatible(
        query
    ):
        emit("provider.fallback", logging.DEBUG, provider="reranker", reason="language")
        return scores
    if not local.enabled("reranker"):
        emit("provider.fallback", logging.DEBUG, provider="reranker", reason="disabled")
        return scores
    unique: dict[str, list[int]] = {}
    prepared = query_terms(query)
    for index, row in enumerate(rows):
        matches = row.get("matches")
        if matches and not any(
            k in CAPTION_CHANNELS and m.get("weight", 1) > 0 for k, m in matches.items()
        ):
            continue
        text = model_passage(passage(row), query, prepared)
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
        # local.rank owns the bounded startup and inference timeout. Cancelling
        # the shared encoder during a cold start also evicts the other models.
        values = await local.rank(
            {"channel": "reranker", "query": query, "passages": list(unique)},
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


def strength(signal):
    if signal["score"] <= 0:
        return 0.0
    return signal.get("weight", 1.0) / math.sqrt(signal.get("rank", 1))


def collect(query, hit, peak, logit, position, channels, lift) -> Rerank:
    matches = hit.get("matches", {})
    base = hit.get("rank_score", 1.0) / peak
    # Direct transcript searches have no RRF. Their global lexical grade
    # survives cross-encoding and is comparable across exhaustive pages.
    info = hit["explanation"]
    if info.get("metric") == "filter" and info.get("reason") == "terms":
        base = info["score"]
    coverage, quality, compatible_id = lexical(query, passage(hit))

    # Compare ranks within each channel. A cue can have both lexical and
    # semantic evidence, but its caption gets just one share of the score.
    signals = {kind: strength(match) for kind, match in matches.items()}
    text = max(signals.pop(kind, 0.0) for kind in CAPTION_CHANNELS)
    text_weight = max(
        (
            m.get("weight", 1.0)
            for k, m in matches.items()
            if k in CAPTION_CHANNELS and m["score"] > 0
        ),
        default=0.0 if matches else 1.0,
    )
    similarity = max(0.0, matches.get("transcript", {}).get("score", 0.0))
    text = 0.25 * text + 0.75 * max(quality, similarity) * text_weight
    if logit is not None:
        # A monotone bounded transform of the model logit, never a probability.
        # Keep large positive logits distinguishable instead of saturating
        # plausible topic mentions and direct answers at almost the same value.
        neural = max(0.0, min(1.0, 0.5 + logit / 24))
        text = 0.60 * neural * text_weight + 0.40 * text
    if not compatible_id:
        text *= 0.2
    signals["transcript"] = text

    # A fixed denominator across the window lets every independent match
    # add support without rewarding a candidate for missing a channel.
    parts = {"fusion": 0.30 * (0.25 * base + 0.75 * info["match_score"])}
    strongest = max(signals, key=signals.__getitem__)
    for kind, value in signals.items():
        if value > 0:
            parts[kind] = value * (0.50 if kind == strongest else 0.20 / max(1, channels - 1))
    if lift is not None:
        parts = {k: v * 0.65 for k, v in parts.items()}
        kind, extra = lift
        if extra > 0:
            parts[kind] = parts.get(kind, 0.0) + 0.35 * extra
    contributions = {k: round(v, 7) for k, v in parts.items()}
    detail: Rerank = {
        "method": "minilm" if logit is not None else "signals",
        "prior": position,
        "score": round(sum(contributions.values()), 6),
        "contributions": contributions,
        "coverage": round(coverage, 4),
    }
    if logit is not None:
        detail["logit"] = round(logit, 4)
        # A text encoder cannot confirm a visual clause or repair a wrong
        # identifier. Blend it only with comparable text evidence.
        if compatible_id and text_weight == 1.0 and not set(matches).difference(CAPTION_CHANNELS):
            info["match_score"] = round(0.70 * info["match_score"] + 0.30 * neural, 6)
    return detail


def relative_strength(head):
    """Compare similarity with other moments in the same modality and query.

    Reserve part of the tie-break for the strongest lift above each
    channel's own median, even when the text model is available.
    """
    rows = [hit.get("matches", {}) for hit in head]
    baseline = {}
    for kind in ("frame", "transcript"):
        values = [m[kind]["score"] for m in rows if kind in m and m[kind].get("weight", 1) > 0]
        if len(values) < 4:
            return []
        baseline[kind] = max(0, median(values))

    def best(matches):
        values = {"frame": 0.0, "transcript": 0.0}
        for kind, typical in baseline.items():
            signal = matches.get(kind)
            if signal and signal["score"] > typical:
                values[kind] = (1 - typical / signal["score"]) * strength(signal)
        return max(values.items(), key=lambda item: item[1])

    return [best(m) for m in rows]


def distinct_passages(rows, budget):
    """Spend a bounded comparison on distinct passages, preserving all occurrences."""
    seen = set()
    first = []
    for row in rows:
        key = (row.get("language"), passage(row))
        if key not in seen:
            seen.add(key)
            first.append(row)
            if len(first) == budget:
                break
    chosen = {id(r) for r in first}
    return first + [r for r in rows if id(r) not in chosen], len(first)


async def rerank(query, rows, *, language=None, limit=20, speech_only=False):
    if not rows:
        return rows
    start = time.perf_counter()
    # Use every candidate's actual evidence to choose the small model window.
    # Keep original positions for explanations, including late promotions.
    prior = {id(row): i for i, row in enumerate(rows, 1)}
    prepared = query_terms(query)
    for row in rows:
        row["explanation"].pop("rerank", None)
        row["explanation"]["match_score"] = round(evidence_score(query, row, prepared=prepared), 6)
    topics = speech_only or all(
        row.get("matches", {}).get("voice", {}).get("weight") == 0 and "frame" not in row["matches"]
        for row in rows
    )
    budget = window_size()
    if topics:
        if speech_only:
            # A word in the requested topic is not proof of what was said.
            # Explicit quotes and transcript filters use their own paths.
            for row in rows:
                if row["explanation"].get("reason") == "terms":
                    row["explanation"].update(confidence=1, reason="similar")
        rows, budget = distinct_passages(rows, budget)
    elif len(rows) > budget and any(row.get("matches") for row in rows):
        # Repeated text is not a new passage. Its picture or other evidence
        # can still be the best match anywhere in the recording.
        leading = rows[:budget]
        present = {passage(row) for row in leading}
        floor = min(
            (
                h["explanation"]["match_score"]
                for h in leading
                if h["explanation"].get("confidence", 1) > 0
            ),
            default=0.0,
        )
        challengers = []
        for row in rows[budget:]:
            if row["explanation"]["match_score"] <= floor:
                continue
            text = passage(row)
            if (
                not text
                or text not in present
                or any(
                    k not in CAPTION_CHANNELS and strength(signal) > 0
                    for k, signal in row.get("matches", {}).items()
                )
            ):
                challengers.append(row)
                present.add(text)
        if challengers:
            leaders = sorted(
                leading + challengers,
                key=lambda row: (
                    -row["explanation"].get("confidence", 0),
                    -row["explanation"]["match_score"],
                ),
            )[:budget]
            chosen = {id(row) for row in leaders}
            rows = leaders + [row for row in rows if id(row) not in chosen]
    head = rows[:budget]
    cross = await cross_scores(query, head, language)
    lifts = relative_strength(head)
    channels = {
        "transcript" if kind in CAPTION_CHANNELS else kind
        for hit in head
        for kind, signal in hit.get("matches", {}).items()
        if strength(signal) > 0
    }
    peak = max(hit.get("rank_score", 1.0) for hit in head) or 1.0
    # Only compare neural scores directly when every passage is eligible
    # for the same model. Preserve evidence tiers and identifier safeguards.
    comparable = topics and len(cross) == len(head) and not prepared[2]
    for i, hit in enumerate(head):
        if comparable:
            logit = cross[i]
            # Stable sigmoid for display. Keep full precision for ordering.
            value = 1 / (1 + math.exp(-abs(logit)))
            score = value if logit >= 0 else 1 - value
            hit["explanation"]["rerank"] = Rerank(
                method="minilm",
                prior=prior[id(hit)],
                logit=round(logit, 4),
                score=score,
                contributions={"transcript": score},
            )
            hit["explanation"]["match_score"] = round(score, 6)
            continue
        lift = lifts[i] if lifts and hit["explanation"].get("confidence") == 1 else None
        hit["explanation"]["rerank"] = collect(
            query, hit, peak, cross.get(i), prior[id(hit)], len(channels), lift
        )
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
