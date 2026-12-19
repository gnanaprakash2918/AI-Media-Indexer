import re

from indexer.domain.clock import parse_elapsed


def parse(source: str):
    blocks = re.split(r"\n[ \t]*\n+", source.removeprefix("\ufeff").replace("\r\n", "\n").strip())
    for block in blocks:
        lines = block.splitlines()
        if lines and lines[0].isdigit():
            lines = lines[1:]
        if len(lines) < 2 or len(lines[0]) > 100:
            raise ValueError("Malformed cue")
        endpoints = lines[0].split("-->")
        if len(endpoints) != 2:
            raise ValueError("Malformed time")
        start, end = [parse_elapsed(s.strip().replace(",", ".")) * 1000 for s in endpoints]
        if start >= end or start.denominator != 1 or end.denominator != 1:
            raise ValueError("Invalid cue interval")
        yield int(start), int(end), "\n".join(lines[1:])
