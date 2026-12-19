import hashlib
import time
from pathlib import Path
from uuid import uuid4

import httpx


def smoke(base):
    with httpx.Client(base_url=base, timeout=15, headers={"X-Indexer": "1"}) as client:
        session = (
            client.post("/api/v1/fixture/session", json={"alias": "reviewer"})
            .raise_for_status()
            .json()
        )
        client.headers["X-CSRF"] = session["csrf"]
        root = "/api/v1/libraries/" + session["memberships"][0]["id"]

        def post(path, **values):
            return (
                client.post(root + path, json=values, headers={"Idempotency-Key": uuid4().hex})
                .raise_for_status()
                .json()
            )

        def upload(path, kind, parent=None):
            data = path.read_bytes()
            row = post(
                "/uploads",
                media_kind=kind,
                size_bytes=len(data),
                display_name=path.name,
                source_binding=parent,
            )
            url = root + "/uploads/" + row["id"] + "/parts/0"

            def send(content):
                return client.put(
                    url,
                    content=content,
                    headers={
                        "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}",
                        "Digest": hashlib.sha256(content).hexdigest(),
                    },
                )

            part = send(data).raise_for_status().json()
            assert send(data).json() == part
            assert send(bytes(len(data))).status_code == 409
            return row["id"], [part["digest"]]

        files = Path(".local/fixtures")
        media, digests = upload(files / "lantern.mp4", "media")
        side, hashes = upload(files / "lantern.srt", "subtitle", media)
        post(f"/uploads/{side}/complete", digests=hashes)
        source = post(f"/uploads/{media}/complete", digests=digests, sidecar_ids=[side])
        video = source["video_id"]
        assert client.get(root + f"/videos/{video}/playback").status_code == 404
        job = post(
            f"/videos/{video}/review",
            decision="reviewed_synthetic_nonpersonal",
            expected_revision=0,
        )
        for _ in range(120):
            status = client.get(root + "/jobs/" + job["job_id"]).raise_for_status().json()["state"]
            if status in ("committed", "failed"):
                break
            time.sleep(0.5)
        assert status == "committed", status
        result = post("/search", query='"Blue Lantern"', filters={"video_ids": [video]})
        assert len(result["items"]) == 1 and result["citations"][0]["span"] == {
            "start_ms": 4000,
            "end_ms": 5300,
        }
        assert not post("/search", query='"Unrelated words"', filters={"video_ids": [video]})[
            "items"
        ]
        assert (
            not client.get(root + f"/videos/{video}/window?start_ms=5300&end_ms=6400")
            .raise_for_status()
            .json()["items"]
        )
        manifest = client.get(root + f"/videos/{video}/playback").raise_for_status().json()
        response = client.get(
            root + "/media/" + manifest["asset_id"], headers={"Range": "bytes=5-18"}
        )
        assert response.status_code == 206 and len(response.content) == 14
        print("PASS upload, replay, quarantine, search, exclusive end and authorized range")
