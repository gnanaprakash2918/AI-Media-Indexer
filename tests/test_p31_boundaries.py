from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from indexer.api.routes.hierarchy import edit_edges, regroup


def test_boundaries_preserve_coverage_and_every_measured_frame():
    chapter = SimpleNamespace(id=uuid4(), start_ms=1000, end_ms=3000)
    source = [
        {"id": uuid4(), "start_ms": 1000, "end_ms": 2000},
        {"id": uuid4(), "start_ms": 2000, "end_ms": 3000},
    ]
    edges = edit_edges(chapter, [2000], "split", 1500)
    rows = regroup(chapter, source, edges, [1000, 1500, 1999, 2000, 2700])
    assert [(r["start_ms"], r["end_ms"], r["keyframes"]) for r in rows] == [
        (1000, 1500, [1000]),
        (1500, 2000, [1500, 1999]),
        (2000, 3000, [2000, 2700]),
    ]
    assert rows[2]["id"] == source[1]["id"]
    assert edit_edges(chapter, edges, "merge", 1500) == [2000]
    assert edit_edges(chapter, edges, "reset", None) is None
    for op, at in [
        ("split", 1000),
        ("split", 3000),
        ("split", 2000),
        ("merge", 1300),
        ("merge", 1000),
        ("merge", 3000),
        ("split", None),
        ("reset", 2500),
    ]:
        with pytest.raises(HTTPException):
            edit_edges(chapter, edges, op, at)
