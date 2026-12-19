import sys

import pytest
from fastapi.testclient import TestClient

from indexer.api.main import create_app
from tools.verify import gates, run


def test_live():
    assert TestClient(create_app()).get("/health/live").json() == {"status": "alive"}


def test_failure():
    assert run([sys.executable, "-c", "raise SystemExit(19)"])["exit"] == 19
    with pytest.raises(ValueError):
        gates("P40")
