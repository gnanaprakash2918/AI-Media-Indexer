"""Evaluate a bounded, preauthorized snapshot. Times share one exact unit per revision."""

from dataclasses import dataclass
from itertools import product

from indexer.domain.clock import duration_union, intersect, overlaps

from .ast import Gap, Plan, Without
from .spaces import normalize


@dataclass(frozen=True)
class Record:
    id: str
    revision: str
    channel: str
    start: int
    end: int
    text: str
    uncertainty: int = 0

    def __post_init__(self):
        if self.end <= self.start or self.uncertainty < 0:
            raise ValueError


def matches(binding, row):
    m = binding.match
    visible = m.role == "seen" and binding.channel == "image" and row.channel in {"face", "object"}
    if not visible and binding.channel != row.channel:
        return False
    if m.exact and m.exact != row.text or m.phrase and m.phrase not in row.text:
        return False
    if m.term and normalize(m.term)[0] not in normalize(row.text)[0]:
        return False
    return not m.category or m.category == row.text


def check(rule, bound, identities, records, coverage):
    if isinstance(rule, Without):
        left, right = bound[rule.start[:-6]], bound[rule.end[:-4]]
        envelope = left.start - left.uncertainty, right.end + right.uncertainty
        if envelope[0] >= envelope[1]:
            return False
        key = (left.revision, rule.channel, rule.match.category)
        uncertain = False
        for row in records:
            if (row.revision, row.channel, row.text) != key:
                continue
            if overlaps(
                (row.start + row.uncertainty, row.end - row.uncertainty),
                (left.start + left.uncertainty, right.end - right.uncertainty),
            ):
                return False
            if overlaps((row.start - row.uncertainty, row.end + row.uncertainty), envelope):
                uncertain = True
        spans = [piece for span in coverage.get(key, ()) if (piece := intersect(span, envelope))]
        if not uncertain and duration_union(spans) == envelope[1] - envelope[0]:
            return True
        return None
    a, b = bound[rule.a], bound[rule.b]
    if rule.op == "distinct":
        return a.id != b.id
    if rule.op == "same_entity":
        if rule.a in identities and rule.b in identities:
            return identities[rule.a] == identities[rule.b]
        return None
    delta = a.uncertainty + b.uncertainty
    if rule.op == "overlaps":
        distance = max(a.start - b.end, b.start - a.end)
        if distance + delta < 0:
            return True
        return False if distance - delta >= 0 else None
    if isinstance(rule, Gap):
        gap = b.start - a.end
        if rule.op == "near":
            gap = max(gap, a.start - b.end)
            low, high = max(0, gap - delta), max(0, gap + delta)
        else:
            low, high = gap - delta, gap + delta
        if high < rule.min_ms or low > rule.max_ms:
            return False
        if rule.min_ms <= low <= high <= rule.max_ms:
            return True
    return None


def evaluate(plan: Plan, records, reviews, coverage, budget=100000):
    unknown = False
    hits: dict[str, tuple] = {}
    for alt in plan.alternatives:
        candidates = [[row for row in records if matches(binding, row)] for binding in alt.bindings]
        for combination in product(*candidates):
            budget -= 1
            if budget < 0:
                return "partial", list(hits.values())
            if len({row.revision for row in combination}) != 1:
                continue
            bound = {
                binding.id: row for binding, row in zip(alt.bindings, combination, strict=True)
            }
            identities = {}
            decisions = []
            for binding in alt.bindings:
                m = binding.match
                if m.entity_alias:
                    review = reviews.get((bound[binding.id].id, m.role))
                    decisions.append(review[0] == m.entity_alias if review else None)
                    if review:
                        identities[binding.id] = review[1]
            decisions.extend(
                check(rule, bound, identities, records, coverage) for rule in alt.rules
            )
            if False in decisions:
                continue
            if None in decisions:
                unknown = True
                continue
            anchor = bound[alt.anchor].id
            hits[anchor] = (anchor, *(v.id for k, v in bound.items() if k != alt.anchor))
    return ("insufficient_evidence" if unknown and not hits else "complete"), list(hits.values())
