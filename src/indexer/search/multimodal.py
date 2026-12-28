"""Bounded tie-breaking on authorized frame ticks and their linked observations."""

from indexer.search.intent import VISUAL

MAX_CLOSE = 4
MAX_GAP = 0.18


def contenders(rows, *, visual=False, contextual=False):
    """Compare the leading close frames on one evidence tier, never whole recordings."""
    if not rows:
        return []
    lead = rows[0]["explanation"]
    if not lead.get("rerank") or lead["confidence"] not in (1, 2):
        return []
    selected = []
    seen = set()
    for hit in rows:
        info = hit["explanation"]
        if (
            info["confidence"] != lead["confidence"]
            or "rerank" not in info
            or (
                not visual
                and not contextual
                and lead["rerank"]["score"] - info["rerank"]["score"] > MAX_GAP
            )
        ):
            break
        frame = hit["matches"].get("frame")
        if not frame or frame["score"] <= 0:
            if visual:
                continue
            break
        if visual:
            key = hit["video_id"], frame["at"]
            if key in seen:
                continue
            seen.add(key)
        selected.append(hit)
        if len(selected) == MAX_CLOSE:
            break
    # Missing pixels cannot count as a negative visual judgement.
    return selected if len(selected) >= 2 else []


def order_visual(rows, selected, scores):
    """Compare like evidence only. Neither captions nor labels can outvote the pixels."""
    for hit, score in zip(selected, scores, strict=True):
        value = round(score, 6)
        hit["explanation"]["rerank"].update(
            vision=value, score=value, contributions={"multimodal": value}
        )
    chosen = {id(hit) for hit in selected}
    leaders = sorted(selected, key=lambda h: -h["explanation"]["rerank"]["vision"])
    rows[:] = leaders + [hit for hit in rows if id(hit) not in chosen]


def context(hit):
    # Face, voice and mask selectors remain structured votes. Never send
    # their names to a model or ask it to verify anyone's identity.
    fields = {}
    if excerpt := hit.get("excerpt"):
        fields["caption"] = excerpt[:420]
    for kind in ("ocr", "object", "sound"):
        match = hit["matches"].get(kind)
        if match and match["score"] > 0 and match.get("text"):
            fields[kind] = match["text"][:160]
    return fields


def rescore(rows, selected, plan, vision, joint):
    """Use the requested model comparison, preserving the original order on ties."""
    contextual = bool(plan.focus - VISUAL)
    for hit, image, combined in zip(selected, vision, joint, strict=True):
        detail = hit["explanation"]["rerank"]
        # A caption can disagree with the pixels. It is a ranking input here
        # only if the validated request asks for contextual evidence.
        score = combined if contextual else image
        detail.update(
            vision=image, joint=combined, score=score, contributions={"multimodal": score}
        )
    # Only reorder the positions we actually compared.
    rows[: len(selected)] = sorted(selected, key=lambda h: -h["explanation"]["rerank"]["score"])
