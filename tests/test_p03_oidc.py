from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from indexer.api.main import create_app
from indexer.db.session import settings


@pytest.fixture
def deployed(monkeypatch):
    from authlib.integrations.starlette_client.apps import StarletteOAuth2App

    issuer = "https://login.test"
    monkeypatch.setattr(settings, "auth_mode", "oidc")
    for key, value in {
        "SESSION_SECRET": "synthetic-test-only" * 3,
        "OIDC_CLIENT_ID": "demo-app",
        "OIDC_CLIENT_SECRET": "fixture",
        "OIDC_CALLBACK": "https://studio.test/api/v1/auth/callback",
        "OIDC_ISSUER": issuer,
        "OIDC_METADATA": issuer + "/.well-known/openid-configuration",
    }.items():
        monkeypatch.setenv(key, value)

    async def discovery(self):
        self.server_metadata.update(issuer=issuer, authorization_endpoint=issuer + "/authorize")
        return self.server_metadata

    monkeypatch.setattr(StarletteOAuth2App, "load_server_metadata", discovery)
    return TestClient(create_app(), base_url="https://studio.test", follow_redirects=False)


def test_deployment_uses_pkce_and_rejects_unbound_callback(deployed):
    login = deployed.get("/api/v1/auth/login")
    assert login.status_code == 302
    params = parse_qs(urlsplit(login.headers["location"]).query)
    assert params["response_type"] == ["code"]
    assert params["code_challenge_method"] == ["S256"]
    assert all(params.get(key) for key in ("state", "nonce", "code_challenge"))
    assert "code_verifier" not in params and "client_secret" not in params
    assert "secure" in login.headers["set-cookie"].lower()
    invalid = deployed.get("/api/v1/auth/callback?state=unrecognized&code=unused")
    assert invalid.status_code == 401
    assert "indexer" not in deployed.cookies


def test_fixture_session_does_not_grant_deployment_access(deployed, monkeypatch):
    import asyncio

    from tools.seed import seed

    monkeypatch.setattr(settings, "auth_mode", "fixture")
    asyncio.run(seed())
    cli = TestClient(create_app(), client=("127.0.0.1", 4234))
    assert (
        cli.post(
            "/api/v1/fixture/session", json={"alias": "reviewer"}, headers={"X-Indexer": "1"}
        ).status_code
        == 200
    )
    monkeypatch.setattr(settings, "auth_mode", "oidc")
    deployed.cookies.set("indexer", cli.cookies["indexer"])
    assert deployed.get("/api/v1/session").status_code == 401
