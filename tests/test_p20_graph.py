from indexer.graph.walk import mentions, walk


def test_links():
    text = "மீரா and Mira, Mira"
    matches = list(mentions(text, {"மீரா", "Mira"}))
    assert len(matches) == 3 and all(text[a:b] == s for a, b, s in matches)
    edges = {"A": [("B", "r1")], "B": [("A", "r1"), ("C", "r2")]}
    assert walk("A", edges, {"r1", "r2"})[0] == ["A", "B", "C"]
    assert walk("A", edges, {"r1"})[0] == ["A", "B"]
