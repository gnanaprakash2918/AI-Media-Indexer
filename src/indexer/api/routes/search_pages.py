"""Stateless continuation over a freshly authorized search."""

import hashlib
import json
from itertools import islice

from fastapi import HTTPException

from indexer.search.rerank import evidence_score

CURSOR_PATTERN = r"^[1-9][0-9]{0,8}\.[a-f0-9]{64}$"


def offset(body):
    return int(body.cursor.split(".", 1)[0]) if body.cursor else 0


def width(body, start):
    # A manual page and a bulk page can resume each other's cursor. The
    # original limit remains part of the query and ranking identity.
    return 512 if start and body.bulk else body.limit


def fingerprint(body, user, result, lists, depth):
    # A cursor is a consistency check only. It never grants access to stored
    # results. On each request the normal retrieval and policy checks run again.
    scope = (
        body.model_dump(mode="json", exclude={"cursor", "bulk"}),
        *(user.get(k) for k in ("tenant_id", "library_id", "principal_id", "epoch")),
        result.get("snapshot"),
        depth,
    )
    digest = hashlib.sha256(json.dumps(scope, default=str, sort_keys=True).encode())
    for rows in lists:
        digest.update(b"\n")
        for row in islice(rows, depth):
            # Protect order and edited evidence. Exclude volatile timers and
            # floating-point model noise that did not change the ordering.
            key = [
                row.get(field)
                for field in (
                    "video_id",
                    "revision_id",
                    "id",
                    "fragment_id",
                    "cue_id",
                    "start_ms",
                    "end_ms",
                    "visual_group",
                    "excerpt",
                    "label",
                    "title",
                )
            ]
            key.extend(
                (k, m.get("at"), m.get("text"), m.get("fragment_id"))
                for k, m in sorted(row.get("matches", {}).items())
            )
            digest.update(json.dumps(key, default=str).encode())
    return f"{depth}.{digest.hexdigest()}"


def continuation(body, user, result, lists, start, width, more):
    if start and body.cursor != fingerprint(body, user, result, lists, start):
        raise HTTPException(409, "Search scope or results changed. Run the search again.")
    return fingerprint(body, user, result, lists, start + width) if more else None


def page(body, user, result, start):
    ranked = result.get("retrieval") or {}
    visual = ranked.get("visual") or {}
    named = result.get("named_clips") or {}
    groups = [result, ranked, visual, named]
    lists = [group.get("items", []) for group in groups]
    more = (
        result.get("coverage", {}).pop("more_cues", False)
        or ranked.get("has_more")
        or visual.get("has_more")
        or named.get("more")
    )
    size = width(body, start)
    end = start + size
    for group, rows in zip(groups, lists, strict=True):
        if len(rows) > end:
            more = True
            if group is not result:
                group["more" if group is named else "has_more"] = True
    result["next_cursor"] = continuation(body, user, result, lists, start, size, more)
    if more:
        if result.get("state") == "complete":
            result["state"] = "partial"
        if "coverage" in result:
            result["coverage"]["complete_for_indexed_scope"] = False
    if start or any(len(rows) > end for rows in lists):
        for group in groups:
            if "items" in group:
                group["items"] = group["items"][start:end]
        result["citations"] = result["citations"][start:end]
    if start:
        # The first response owns the answer and its supporting citations.
        result["answer"] = None


def annotate(query, result):
    """Provide one bounded match score for every card, including unreranked rows."""
    retrieval = result.get("retrieval") or {}
    for group in (
        result,
        retrieval,
        retrieval.get("visual"),
        result.get("tracks"),
        result.get("named_clips"),
        result.get("overlap_clips"),
        result.get("agent"),
    ):
        if not group:
            continue
        for key in ("items", "alternatives"):
            for row in group.get(key, []):
                info = row.get("explanation")
                if not info:
                    continue
                if info["confidence"] == 0:
                    info["match_score"] = 0.0
                elif "match_score" not in info:
                    info["match_score"] = round(evidence_score(query, row), 6)
