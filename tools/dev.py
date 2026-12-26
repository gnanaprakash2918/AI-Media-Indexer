import argparse
import json
import secrets
import socket
import subprocess
from pathlib import Path


def storage_override(project: str, volumes: set[str]) -> list[str]:
    """Keep explicitly isolated projects independent of the local installation."""
    if project != "ai-media-indexer":
        return []
    keys = ("pg", "objects", "vectors")
    current = {f"{project}_{key}" for key in keys}
    legacy = {f"media-indexer-fresh_{key}" for key in keys}
    present = volumes & (legacy | current)
    if present == legacy:
        return ["-f", "infra/compose.legacy.yaml"]
    if present and present != current:
        raise RuntimeError(
            "Ambiguous or incomplete storage volumes. Check docker volume ls and RUN.md "
            "before starting. No volumes were changed."
        )
    return []


def ensure_bucket(client, name: str):
    from botocore.exceptions import ClientError

    try:
        client.head_bucket(Bucket=name)
    except ClientError as exc:
        if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
            raise
        client.create_bucket(Bucket=name)
        client.head_bucket(Bucket=name)


def storage():
    from indexer.db.session import Settings
    from indexer.storage.s3 import S3

    compose = ["docker", "compose", "--env-file", ".env", "-f", "infra/compose.yaml"]
    project = json.loads(subprocess.check_output([*compose, "config", "--format", "json"]))["name"]
    volumes = set(subprocess.check_output(["docker", "volume", "ls", "-q"], text=True).splitlines())
    compose.extend(storage_override(project, volumes))
    # Use the same loopback endpoint as the local Compose ports, even if an
    # unrelated remote S3 endpoint is configured in the calling environment.
    settings = Settings(s3_endpoint="http://127.0.0.1:9000")
    if not settings.s3_access_key or not settings.s3_secret_key or not settings.s3_bucket:
        raise RuntimeError("Local S3 credentials and bucket are required. Check .env.")
    store = S3(settings)
    subprocess.run([*compose, "up", "-d", "--wait", "postgres", "qdrant", "objects"], check=True)
    ensure_bucket(store.client, store.bucket)


def init():
    from cryptography.fernet import Fernet

    for folder in ("objects", "models", "fixtures"):
        Path(".local", folder).mkdir(parents=True, exist_ok=True)
    key = Path(".local/query.key")
    if not key.exists():
        with key.open("xb") as target:
            target.write(Fernet.generate_key())
        key.chmod(0o600)
    if Path(".env").exists():
        print("Keeping existing configuration")
        return
    for port in (5432, 6333, 9000, 18001, 5173):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                if port in (18001, 5173):
                    print(f"Port {port} busy. Use the documented alternate ports.")
                else:
                    raise
    password, access, secret = [secrets.token_hex(24) for _ in range(3)]
    with Path(".env").open("x") as out:
        out.write(f"""PROFILE=fixture
AUTH_MODE=local
DATABASE_URL=postgresql+asyncpg://indexer:{password}@127.0.0.1:5432/indexer
POSTGRES_PASSWORD={password}
S3_ACCESS_KEY={access}
S3_SECRET_KEY={secret}
S3_BUCKET=indexer-development
""")
    auth = {
        "identities": [
            {
                "name": "dev",
                "credentials": [{"accessKey": access, "secretKey": secret}],
                "actions": ["Admin", "Read", "Write", "List", "Tagging"],
            }
        ]
    }
    Path(".local/s3.json").write_text(json.dumps(auth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "storage", "seed", "smoke"])
    parser.add_argument("--base", default="http://127.0.0.1:18001")
    args = parser.parse_args()
    if args.action == "init":
        init()
    elif args.action == "storage":
        storage()
    elif args.action == "smoke":
        from tools.smoke import smoke

        smoke(args.base)
    else:
        import asyncio

        from tools.seed import seed

        asyncio.run(seed())
