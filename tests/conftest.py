import pytest

from indexer.db.session import settings


@pytest.fixture
def fixture_accounts(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "fixture")
