"""Rank-aware one-to-one temporal matching of half-open occurrence spans."""

from bisect import bisect_left
from collections import defaultdict, deque
from statistics import mean


def span(row):
    video, revision = row["video_id"], row["revision_id"]
    a, b = row["start_ms"], row["end_ms"]
    if (
        not all(isinstance(x, str) and x for x in (video, revision))
        or type(a) is not int
        or type(b) is not int
        or not 0 <= a < b
    ):
        raise ValueError("Invalid occurrence")
    return video, revision, a, b


def candidates(gold, hits):
    by_source = defaultdict(list)
    for i, (video, rev, a, b) in enumerate(gold):
        by_source[video, rev].append((a, b, i))
    for events in by_source.values():
        events.sort()
    for video, rev, start, end in hits:
        events = by_source.get((video, rev), [])
        # At IoU >= 1/2 a label may extend by at most the hit duration on either side.
        left = bisect_left(events, (start - (end - start),))
        right = bisect_left(events, (end,))
        options = []
        for a, b, i in events[left:right]:
            intersection = min(b, end) - max(a, start)
            union = max(b, end) - min(a, start)
            if 2 * intersection >= union:
                options.append((intersection / union, i, intersection * 100 // union))
        yield sorted(options, key=lambda row: (-row[0], row[1]))


def assign(edges, threshold):
    """Extend the maximum matching for each prefix without recursive depth limits."""
    owner = {}
    choices = {}
    exhausted = set()

    def augment(root):
        queue = deque([root])
        via = {}
        while queue:
            rank = queue.popleft()
            for _, target, percent in edges[rank]:
                if percent < threshold or target in exhausted or target in via:
                    continue
                via[target] = rank
                if target in owner:
                    queue.append(owner[target])
                    continue
                while True:
                    rank = via[target]
                    owner[target] = rank
                    previous = choices.get(rank)
                    choices[rank] = target
                    if previous is None:
                        break
                    target = previous
                return True
        # Every reached label is owned, and each owner's alternatives are
        # confined to this set or an earlier exhausted set. Later hits add
        # no alternatives to those owners, so no augmenting path can use them.
        exhausted.update(via)
        return False

    ranks = []
    for root, options in enumerate(edges):
        if not options:
            continue
        # Sparse, unambiguous hits need no search queue.
        _, target, percent = options[0]
        if percent >= threshold and target not in owner:
            owner[target] = root
            choices[root] = target
        elif not augment(root):
            continue
        ranks.append(root + 1)
    return ranks, choices


def measure(truth, prediction):
    gold = [span(row) for row in truth["accepted_occurrences"]]
    hits = [span(row) for row in prediction["ordered_hits"]]
    if len(set(gold)) != len(gold):
        raise ValueError("Duplicate accepted occurrence")
    if truth["expected_action"] == "abstain":
        if gold:
            raise ValueError("An abstention cannot require positive occurrences")
        return {}, []
    if not gold:
        raise ValueError("Missing positive labels")
    edges = list(candidates(gold, hits))
    aps = []
    errors = []
    for threshold in range(50, 100, 5):
        ranks, choices = assign(edges, threshold)
        aps.append(sum(n / r for n, r in enumerate(ranks, 1)) / len(gold))
        if threshold == 50:
            for rank, index in choices.items():
                _, _, a, b = gold[index]
                _, _, start, end = hits[rank]
                errors.append(
                    (
                        abs(a - start),
                        abs(b - end),
                        (min(b, end) - max(a, start)) / (max(b, end) - min(a, start)),
                    )
                )
    count = len(errors)
    return {
        "ap_50": aps[0],
        "ap_50_95": mean(aps),
        "occurrence_recall_50": count / len(gold),
        "occurrence_f1_50": 2 * count / (len(gold) + len(hits)),
    }, errors
