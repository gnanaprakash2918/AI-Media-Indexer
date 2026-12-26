import json
from pathlib import Path

from indexer.api.main import create_app

if __name__ == "__main__":
    Path("apps/web/openapi.json").write_text(
        json.dumps(create_app().openapi(), sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
