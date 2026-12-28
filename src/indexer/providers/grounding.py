"""One local, bounded generation session per question with no external tools."""

import asyncio
import json
import logging
from contextlib import suppress
from pathlib import Path

from indexer.db.session import settings
from indexer.telemetry import emit, tracked

PYTHON = Path(".local/masks-gpu/Scripts/python.exe")
ROOT = Path(".local/models/qwen3-vl-2b")
AGENT_LOCK = asyncio.Lock()


def available():
    return (
        settings.auth_mode == "local"
        and settings.object_backend == "local"
        and settings.profile == "fixture"
        and settings.local_retrieval
        and PYTHON.is_file()
        and Path("profiles/rag.json").is_file()
        and (ROOT / "model.safetensors").is_file()
        and all(
            (ROOT / name).is_file()
            for name in json.loads(Path("profiles/rag.json").read_bytes())["files"]
        )
    )


class Grounder:
    def __init__(self, disconnected=None):
        self.disconnected = disconnected
        self.process: asyncio.subprocess.Process | None = None

    async def close(self):
        if self.process:
            proc, self.process = self.process, None
            try:
                if proc.stdin:
                    proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=4)
                except TimeoutError:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
            finally:
                AGENT_LOCK.release()
                emit("provider.stop", logging.DEBUG, provider="verifier")

    async def _check_client(self):
        if self.disconnected and await self.disconnected():
            raise ConnectionAbortedError("Client disconnected")

    async def classify(self, scene: str, *, named=False):
        from indexer.providers.prompts import scene_v1
        from indexer.search.agent import clean, packet

        request = packet(request=scene)
        if not named:
            result = await self.predict(scene_v1.CLASSIFY, request, [], 160)
            return scene_v1.Intent.model_validate_json(result).checked(scene)

        # Separate the choice of track from the contents of a turn or scene.
        # A voice request need not contain any words to look up in the transcript.
        if scene == "PERSON_1":
            return scene_v1.Intent(kind="other")
        role = (await self.predict(scene_v1.ROLE, request, [], 8)).strip().casefold()
        if role not in ("voice", "face", "both", "any"):
            raise ValueError("Invalid participant role")
        if "PERSON_2" in scene and role in ("voice", "both"):
            # The co-observation join only proves simultaneous face detections.
            raise ValueError("Multiple speaker roles require separate evidence")
        predicate = clean(scene.replace("PERSON_1", "").replace("PERSON_2", "").strip())

        async def check(prompt, data):
            answer = (await self.predict(prompt, data, [], 8)).strip().casefold()
            if answer not in ("yes", "no"):
                raise ValueError("Invalid planner decision")
            return answer == "yes"

        async def extract(prompt):
            phrase = (await self.predict(prompt, predicate, [], 160)).strip()
            return "" if phrase == "NONE" else phrase

        topic = visual = ""
        if role in ("voice", "both"):
            topic = await extract(scene_v1.TOPIC)
            if topic:
                verdict = await self.predict(
                    scene_v1.TOPIC_CHECK, packet(request=scene, phrase=topic), [], 8
                )
                if verdict.strip().casefold() == "activity":
                    topic = ""
                elif verdict.strip().casefold() != "content":
                    raise ValueError("Invalid topic decision")
        if role in ("face", "both"):
            visual = await extract(scene_v1.PREDICATE)
        kind = "other"
        if visual:
            kind = (
                "motion" if await check(scene_v1.ACTIVITY, packet(scene=visual)) else "appearance"
            )
        return scene_v1.Intent.model_validate(
            {"kind": kind, "role": role, "visual": visual, "speech": topic}
        ).checked(scene)

    @tracked
    async def predict(self, system, prompt, evidence, limit=112):
        await self._check_client()
        if not available():
            raise RuntimeError("Local verifier unavailable")
        if not self.process:
            async with asyncio.timeout(30):
                await AGENT_LOCK.acquire()
            try:
                from indexer.providers.clips import moments

                await moments.shutdown()
                emit("provider.start", provider="verifier")
                self.process = await asyncio.create_subprocess_exec(
                    str(PYTHON.resolve()),
                    "-m",
                    "tools.local_rag",
                    "serve",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    limit=32768,
                )
            except BaseException:
                AGENT_LOCK.release()
                raise
        p = self.process
        assert p.stdin and p.stdout
        raw = json.dumps(
            {"system": system, "prompt": prompt, "evidence": evidence, "limit": limit}
        ).encode()
        if len(raw) > 2500000:
            raise ValueError("Input too large")
        async with asyncio.timeout(75):
            p.stdin.write(raw + b"\n")
            await p.stdin.drain()
            task = asyncio.create_task(p.stdout.readline())
            try:
                while not task.done():
                    await asyncio.wait([task], timeout=0.6)
                    await self._check_client()
                response = task.result()
            finally:
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
        if not response:
            raise RuntimeError("Local verifier stopped")
        output = json.loads(response)["output"]
        emit("provider.batch", logging.DEBUG, provider="verifier")
        return output
