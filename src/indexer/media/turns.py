from indexer.domain.clock import duration_union, intersect


def assign(word, turns):
    weights: dict[str, list[tuple]] = {}
    for speaker, start, end in turns:
        overlap = intersect(word, (start, end))
        if overlap:
            weights.setdefault(speaker, []).append(overlap)
    ordered = sorted(
        ((duration_union(spans), speaker) for speaker, spans in weights.items()), reverse=True
    )
    if not ordered or len(ordered) > 1 and ordered[1][0] >= 0.8 * ordered[0][0]:
        return None, ordered
    return ordered[0][1], ordered


def diary(authorized_turns, speaker):
    spans = sorted((a, b) for who, a, b in authorized_turns if who == speaker)
    return spans, duration_union(spans)
