import pytest

from indexer.worker.budget import Budget


def test_reservation():
    budget = Budget(100, 20, 60)
    with budget.reserve("a", 50):
        with pytest.raises(BufferError), budget.reserve("a", 15):
            pass
        with budget.reserve("b", 30):
            with pytest.raises(BufferError), budget.reserve("c", 1):
                pass
            with budget.reserve("c", 20, interactive=True):
                assert budget.used == 100
    assert budget.used == 0
