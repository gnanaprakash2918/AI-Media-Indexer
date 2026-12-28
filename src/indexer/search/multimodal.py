"""Bounded tie-breaking on authorized frame ticks and their linked observations."""

from indexer.search.intent import VISUAL

MAX_CLOSE = 4
MAX_GAP = 0.18


def contenders(rows, *, visual=False):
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
            or (not visual and lead["rerank"]["score"] - info["rerank"]["score"] > MAX_GAP)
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
    """Add bounded support above the weakest competitor. Never penalize an unscored tail."""
    visual_share = 0.8 if plan.focus == VISUAL else 0.5 if plan.focus else 0.65
    values = [
        visual_share * image + (1 - visual_share) * combined
        for image, combined in zip(vision, joint, strict=True)
    ]
    floor = min(values)
    for hit, image, combined, value in zip(selected, vision, joint, values, strict=True):
        detail = hit["explanation"]["rerank"]
        detail.update(vision=round(image, 5), joint=round(combined, 5))
        # The model's yes/no scores are not calibrated probabilities.
        # Ignore weak verdicts and near ties. Keep all first-pass evidence.
        bonus = round(min(0.18, 0.40 * max(0, value - floor - 0.06)), 6)
        if value > 0.5 and bonus:
            detail["contributions"]["multimodal"] = bonus
            detail["score"] = round(detail["score"] + bonus, 6)
    # Only reorder the positions we actually compared.
    rows[: len(selected)] = sorted(selected, key=lambda h: -h["explanation"]["rerank"]["score"])
