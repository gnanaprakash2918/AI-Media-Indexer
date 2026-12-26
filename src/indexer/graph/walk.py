from collections import deque

import regex


def mentions(text, dictionary):
    for name in sorted(dictionary):
        if name:
            for match in regex.finditer(
                r"(?<!\w)" + regex.escape(name) + r"(?!\w)", text, flags=regex.IGNORECASE
            ):
                yield match.start(), match.end(), match.group()


def walk(authorized_root, adjacency, approved, depth=2, limit=200):
    if not 0 <= depth <= 2 or not 1 <= limit <= 200:
        raise ValueError
    queue = deque([(authorized_root, 0)])
    seen = {authorized_root}
    nodes = [authorized_root]
    while queue:
        source, hops = queue.popleft()
        if hops >= depth:
            continue
        for target, review in adjacency.get(source, ()):
            if review not in approved or target in seen:
                continue
            if len(seen) >= limit:
                return nodes, True
            seen.add(target)
            nodes.append(target)
            queue.append((target, hops + 1))
    return nodes, False
