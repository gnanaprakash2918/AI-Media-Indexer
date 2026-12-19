import json
from uuid import uuid4

from indexer.telemetry import record


def test_no_content():
    key = str(uuid4())
    row = record(request_id=key, query="secret", caption="secret", stage="secret", job_id="secret")
    assert row["request_id"] == key and "secret" not in json.dumps(row)
