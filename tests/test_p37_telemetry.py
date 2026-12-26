import json
from uuid import uuid4

from indexer.telemetry import record


def test_no_content():
    key = str(uuid4())
    row = record(request_id=key, query="secret", caption="secret", stage="secret", job_id="secret")
    assert row["request_id"] == key and "secret" not in json.dumps(row)


def test_release_settings_supply_the_issuer_and_limit_sign_in_secrets_to_api():
    from pathlib import Path

    import yaml

    services = yaml.safe_load(Path("infra/compose.release.yaml").read_bytes())["services"]
    api = services["api"]["environment"]
    for name in (
        "OIDC_ISSUER",
        "OIDC_METADATA",
        "OIDC_CLIENT_ID",
        "OIDC_CLIENT_SECRET",
        "OIDC_CALLBACK",
        "SESSION_SECRET",
    ):
        assert api[name] == "${" + name + ":?}"
        assert name not in services["worker"]["environment"]
        assert name not in services["migrate"]["environment"]
    for name in ("api", "worker", "migrate"):
        assert services[name]["environment"]["AUTH_MODE"] == "oidc"
        assert services[name]["environment"]["DATABASE_URL"] == "${DATABASE_URL:?}"


def test_validation_errors_never_echo_request_data():
    from fastapi.testclient import TestClient

    from indexer.api.main import create_app

    with TestClient(create_app(), client=("127.0.0.1", 5001)) as client:
        result = client.post("/api/v1/fixture/session", json={"alias": "private-test-value"})
        assert result.status_code == 422
        assert "private-test-value" not in result.text
        assert result.headers["X-Request-ID"]
