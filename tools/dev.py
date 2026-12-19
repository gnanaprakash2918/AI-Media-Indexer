import argparse
import json
import secrets
import socket
from pathlib import Path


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
AUTH_MODE=fixture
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
    parser.add_argument("action", choices=["init", "seed", "smoke"])
    parser.add_argument("--base", default="http://127.0.0.1:18001")
    args = parser.parse_args()
    if args.action == "init":
        init()
    elif args.action == "smoke":
        from tools.smoke import smoke

        smoke(args.base)
    else:
        import asyncio

        from tools.seed import seed

        asyncio.run(seed())
