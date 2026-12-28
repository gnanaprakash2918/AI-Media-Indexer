"""Evidence behind retrieval and citation selection, without model reasoning or prompt data."""

from typing import Literal, NotRequired, TypedDict

from indexer.search.fuse import vote_weight
from indexer.search.parse import FRAGMENT


class Signal(TypedDict):
    channel: str
    at: int
    value: float
    rank: NotRequired[int]
    retry: NotRequired[bool]


class RankVote(TypedDict):
    source: str
    rank: int
    weight: NotRequired[float]


class Rerank(TypedDict):
    method: Literal["signals", "minilm", "facets"]
    prior: int
    score: float
    logit: NotRequired[float]
    vision: NotRequired[float]
    joint: NotRequired[float]
    coverage: NotRequired[float]
    contributions: NotRequired[dict[str, float]]
    weakest_rank: NotRequired[int]


class Explanation(TypedDict):
    match_score: NotRequired[float]
    rerank: NotRequired[Rerank]
    metric: Literal["fusion", "similarity", "filter", "sequence"]
    score: float
    confidence: int
    reason: str
    signals: list[Signal]
    votes: list[RankVote]


def direct(reason: str, *, detector=None, at=0, channel="track", term_grade=1.0) -> Explanation:
    """The filter passed. Detector confidence, when measured, has its own scale."""
    signals: list[Signal] = []
    if detector is not None:
        signals.append({"channel": channel, "at": at, "value": detector})
    confidence = 2
    if reason in ("exact", "neighbor"):
        confidence = 3
    elif reason == "overlap" or term_grade == FRAGMENT:
        confidence = 1
    return {
        "metric": "filter",
        "score": term_grade,
        "confidence": confidence,
        "reason": reason,
        "signals": signals,
        "votes": [],
    }


def similarity(row, channel="frame") -> Explanation:
    value = row["score"]
    return {
        "metric": "similarity",
        "match_score": min(1.0, max(0.0, value)),
        "score": value,
        "confidence": 1 if value > 0 else 0,
        "reason": "similar" if value > 0 else "weak",
        "signals": [{"channel": channel, "at": row["start_ms"], "value": value}],
        "votes": [],
    }


def ordered(row, first, then) -> Explanation:
    visual = "frame" in (first, then)
    return {
        "metric": "sequence",
        "score": row["weight"],
        "confidence": 1 if visual else 2,
        "reason": "visual_order" if visual else "order",
        "signals": [
            {
                "channel": kind if kind == "frame" else "filter",
                "at": row[key]["at"],
                "value": row[key]["score"],
            }
            for key, kind in (("first", first), ("then", then))
        ],
        "votes": [],
    }


def combined_basis(matches, paired=False) -> tuple[int, str]:
    """Use the same evidence scale for shortlist selection and the displayed explanation."""
    positive = {channel for channel, match in matches.items() if match["score"] > 0}
    if (
        positive.intersection({"transcript", "keyword"})
        and "frame" not in positive
        and matches.get("voice", {}).get("weight") == 0
    ):
        # Unquoted words during this turn are topical suggestions. A keyword
        # overlap cannot confirm authorship or outrank every paraphrase.
        return 1, "similar"
    if "face" in positive and matches["face"].get("weight") == 0:
        return 1, "face_scene"
    if "face" in positive and matches["face"].get("faces"):
        return 2, "face_pair"
    if paired:
        reason = "paired"
    elif positive & {"sound", "object", "face", "voice", "mask"}:
        reason = "event_alignment" if len(positive) > 1 else "event"
    elif "keyword" in positive:
        reason = "terms"
    elif "ocr" in positive:
        reason = "screen"
    elif "frame" in positive and "transcript" in positive:
        reason = "aligned"
    else:
        reason = "similar" if positive else "weak"
    confidence = 0 if not positive else 1 if reason in ("similar", "aligned") else 2
    # A mention of a cup is supporting evidence for "holding a cup". It
    # cannot satisfy the visual condition ahead of every frame in the index.
    if (
        confidence == 2
        and not paired
        and not any(
            matches[k].get("weight", 1.0) == 1.0 for k in positive - {"frame", "transcript", "bm25"}
        )
    ):
        confidence = 1
    return confidence, reason


def combined(row, paired=False) -> Explanation:
    signals: list[Signal] = []
    votes: list[RankVote] = []
    for channel, match in row["matches"].items():
        signal: Signal = {"channel": channel, "value": match["score"], "at": match["at"]}
        if rank := match.get("rank"):
            signal["rank"] = rank
            weight = vote_weight(row["matches"], channel)
            if weight > 0:
                vote: RankVote = {"source": channel, "rank": rank}
                if weight != 1.0:
                    vote["weight"] = weight
                votes.append(vote)
        signals.append(signal)
    confidence, reason = combined_basis(row["matches"], paired)
    return {
        "metric": "fusion",
        "score": row["rank_score"],
        "confidence": confidence,
        "reason": reason,
        "signals": signals,
        "votes": votes,
    }


def merge(rows, votes, score, *, retry=False) -> Explanation:
    """Record actual reciprocal-rank contributions before diversity promotion."""
    signals: list[Signal] = []
    parts = []
    for row, vote in zip(rows, votes, strict=True):
        info = row["explanation"]
        if not retry or vote["source"] == "original":
            parts.append(info)
        for signal in info["signals"]:
            if retry and vote["source"] == "retry":
                signal = {**signal, "retry": True}
            if signal not in signals:
                signals.append(signal)
    only_retry = retry and not parts
    best = rows[0]["explanation"] if only_retry else max(parts, key=lambda p: p["confidence"])
    merged: Explanation = {
        "metric": "fusion",
        "score": score,
        "votes": votes,
        "signals": signals,
        "reason": "retry" if only_retry else best["reason"],
        "confidence": min(best["confidence"], 1 if only_retry else 2),
    }
    for part in parts:
        if "match_score" in part:
            merged["match_score"] = part["match_score"]
        if "rerank" in part:
            merged["rerank"] = part["rerank"]
            break
    return merged


def final(hit, *, cited=False, literal=False) -> Explanation:
    info: Explanation = hit["explanation"]
    if cited and not literal:
        return {
            **info,
            "confidence": 3,
            "reason": "verified_pair"
            if hit.get("_verified_pair")
            else "verified_motion"
            if hit.get("_verified_motion")
            else "verified_image"
            if "frame_ms" in hit
            else "verified_text",
        }
    if hit.get("_declined"):
        return {**info, "confidence": 0, "reason": "declined"}
    return info
