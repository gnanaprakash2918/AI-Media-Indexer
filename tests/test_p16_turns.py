from indexer.media.turns import assign, diary


def test_duet():
    turns = [("A", 0, 2000), ("B", 1000, 2500), ("A", 4000, 5000)]
    assert assign((1050, 1100), turns)[0] is None
    assert assign((500, 1000), turns)[0] == "A"
    assert diary(turns, "A") == ([(0, 2000), (4000, 5000)], 3000)
