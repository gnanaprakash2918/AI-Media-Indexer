from heapq import merge


def joins(left, right):
    """Sweep start/end events. Ends sort first at a shared tick."""

    def boundaries(rows, side):
        for i, (a, b) in enumerate(rows):
            if a >= b:
                raise ValueError("Empty interval")
            yield a, 1, side, i
            yield b, 0, side, i

    active: tuple[set[int], set[int]] = (set(), set())
    for _, opening, side, i in merge(sorted(boundaries(left, 0)), sorted(boundaries(right, 1))):
        if not opening:
            active[side].remove(i)
            continue
        for j in active[1 - side]:
            yield (j, i) if side else (i, j)
        active[side].add(i)


def segments(duration, cuts, limit=30000):
    if duration <= 0 or limit <= 0:
        raise ValueError
    start = 0
    for end in sorted({cut for cut in cuts if 0 < cut < duration} | {duration}):
        while end - start > limit:
            yield start, start + limit
            start += limit
        yield start, end
        start = end
