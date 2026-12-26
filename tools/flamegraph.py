"""Render two py-spy raw captures of tools.profile replay as a standalone SVG."""

import argparse
from collections import Counter, defaultdict
from html import escape
from pathlib import Path


def summarize(lines):
    counts = Counter()
    for line in lines:
        stack, _, samples = line.strip().rpartition(" ")
        parts = stack.replace("\\", "/").split(";")
        if "replay (tools/profile.py)" not in parts:
            continue
        start = parts.index("replay (tools/profile.py)") + 1
        # Keep function names only. Never carry paths or command lines into the report.
        names = tuple(p.split(" (")[0].split(".<locals>.")[-1] for p in parts[start:])
        for depth in range(len(names) + 1):
            counts[names[:depth]] += int(samples)
    if not counts[()]:
        raise ValueError("Missing replay samples. Record with py-spy --format raw --nolineno")
    return counts


def render(before, after):
    width = 1200
    depth = max(len(path) for counts in (before, after) for path in counts)
    height = 100 + depth * 25
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {146 + height * 2}" '
            'role="img" aria-labelledby="title desc">'
        ),
        '<title id="title">Media indexer CPU flame graphs</title>',
        (
            '<desc id="desc">Before and after on the same synthetic workloads. Read from the '
            "bottom up. Width is the share of samples within each run, including callees.</desc>"
        ),
        (
            "<style>text{font:16px sans-serif;fill:#162f42}.heading{font:bold 24px sans-serif}"
            ".name{font:14px monospace}g:hover rect{stroke:#162f42;stroke-width:2}</style>"
        ),
        '<rect width="100%" height="100%" fill="#fafbfc"/>',
        '<text class="heading" x="40" y="45">Media indexer  /  CPU flame graphs</text>',
        (
            '<text x="40" y="77">Read from the bottom up. Width shows the share of each run, '
            "including calls above it. Hover over a block for its full stack.</text>"
        ),
    ]
    for i, (title, counts, palette) in enumerate(
        [
            ("Before", before, ("#f19464", "#f5b767", "#f9cf8e")),
            ("After", after, ("#57bdb4", "#80d3c8", "#afe5da")),
        ]
    ):
        y = 127 + i * height
        total = counts[()]
        svg.append(f'<text class="heading" x="40" y="{y}">{title}  /  {total:,} samples</text>')
        offsets = defaultdict(float)
        scale = width / total
        for path in sorted(counts):
            if not path:
                continue
            parent = path[:-1]
            x = offsets[path] = offsets[parent]
            n = counts[path]
            offsets[parent] += n * scale
            w = n * scale
            top = y + 20 + (depth - len(path)) * 25
            label = escape(" → ".join(path))
            color = palette[(len(path) - 1) % 3]
            unit = "sample" if n == 1 else "samples"
            svg.append(
                f"<g><title>{label} · {n} {unit} · {n / total:.1%}</title>"
                f'<rect x="{40 + x:.2f}" y="{top}" width="{w:.2f}" height="24" '
                f'fill="{color}" stroke="white"/>'
            )
            if w >= 48:
                name = path[-1]
                capacity = int((w - 12) / 8.5)
                if len(name) > capacity:
                    name = name[: capacity - 1] + "…"
                svg.append(
                    f'<text class="name" x="{46 + x:.2f}" y="{top + 17}">{escape(name)}</text>'
                )
            svg.append("</g>")
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.before.open(encoding="utf-8") as a, args.after.open(encoding="utf-8") as b:
        args.out.write_text(render(summarize(a), summarize(b)), encoding="utf-8")
