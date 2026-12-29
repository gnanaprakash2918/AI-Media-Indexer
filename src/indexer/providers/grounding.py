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
            # The small local model can confuse a channel with a scene kind
            # when asked for all fields at once. Split only mixed requests.
            channel = (await self.predict(scene_v1.CHANNEL, request, [], 8)).strip().casefold()
            if channel == "mixed":
                result = await self.predict(scene_v1.CLASSIFY, request, [], 160)
                return scene_v1.Intent.model_validate_json(result).checked(scene)
            if channel in ("speech", "screen"):
                prompt = scene_v1.TOPIC if channel == "speech" else scene_v1.SCREEN_TEXT
                phrase = (await self.predict(prompt, clean(scene), [], 160)).strip()
                if not phrase or phrase == "NONE":
                    phrase = scene
                return scene_v1.Intent.model_validate({"kind": "other", channel: phrase}).checked(
                    scene
                )
            if channel == "sound":
                # Event matching tokenizes this text against indexed labels.
                return scene_v1.Intent(kind="other", sound=scene)
            if channel in ("motion", "appearance", "other"):
                # The full original query is the default visual prompt.
                return scene_v1.Intent.model_validate({"kind": channel})
            raise ValueError("Invalid search channel")

        # Separate the choice of track from the contents of a turn or scene.
        # A voice request need not contain any words to look up in the transcript.
        predicate = clean(scene.replace("PERSON_1", "").replace("PERSON_2", "").strip())
        if "PERSON_2" in scene:
            # Ask about the activity alone. Two placeholders can bias the model
            # toward "both", which denotes modalities, not a count of people.
            role = (await self.predict(scene_v1.PAIR_ROLE, predicate, [], 8)).strip().casefold()
            if role != "face":
                raise ValueError("Multiple speaker roles require separate evidence")
        else:
            role = (await self.predict(scene_v1.ROLE, request, [], 8)).strip().casefold()
            if role not in ("voice", "face", "both", "any"):
                raise ValueError("Invalid participant role")
            if not predicate:
                # A name by itself supplies no evidence for narrowing the role.
                return scene_v1.Intent(kind="other")
            if role == "any":
                raise ValueError("Missing participant role")

        async def check(prompt, data):
            answer = (await self.predict(prompt, data, [], 8)).strip().casefold()
            if answer not in ("yes", "no"):
                raise ValueError("Invalid planner decision")
            return answer == "yes"

        async def extract(prompt, text):
            phrase = (await self.predict(prompt, text, [], 160)).strip()
            if "PERSON_1" in phrase.upper() or "PERSON_2" in phrase.upper():
                raise ValueError("Participant is not a predicate")
            return "" if phrase == "NONE" else phrase

        topic = visual = ""
        if role in ("voice", "both"):
            # Keep the grammatical subject of the speech request so the model
            # can distinguish an utterance from the activity of speaking.
            topic = await extract(
                scene_v1.MIXED_TOPIC if role == "both" else scene_v1.TOPIC, clean(scene)
            )
            if topic:
                verdict = await self.predict(
                    scene_v1.TOPIC_CHECK, packet(request=scene, phrase=topic), [], 8
                )
                if verdict.strip().casefold() == "activity":
                    topic = ""
                elif verdict.strip().casefold() != "content":
                    raise ValueError("Invalid topic decision")
        if role == "both" and not topic:
            # Re-evaluate the condition without the name. The second decision
            # distinguishes mere on-camera speech from an additional action.
            review = (
                (await self.predict(scene_v1.REVIEW_ROLES, predicate, [], 8)).strip().casefold()
            )
            if review == "visual":
                role = "face"
                visual = await extract(scene_v1.PREDICATE, predicate)
                if not visual:
                    raise ValueError("Missing visual condition")
            elif review == "mixed":
                visual = await extract(scene_v1.ALONGSIDE_SPEECH, clean(scene))
            elif review != "speaker":
                raise ValueError("Invalid participant review")
        elif role == "both":
            visual = await extract(scene_v1.MIXED_ACTIVITY, predicate)
        elif role == "face":
            visual = await extract(scene_v1.PREDICATE, predicate)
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
        cold_start = self.process is None
        if cold_start:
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
        assert p is not None and p.stdin and p.stdout
        raw = json.dumps(
            {"system": system, "prompt": prompt, "evidence": evidence, "limit": limit}
        ).encode()
        if len(raw) > 2500000:
            raise ValueError("Input too large")
        try:
            # The first prediction also verifies and loads local model files.
            async with asyncio.timeout(120 if cold_start else 75):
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
        except BaseException:
            # The line protocol has no request IDs. A late reply would otherwise
            # be accepted by the next classification or evidence check.
            await self.close()
            raise
        if not response:
            raise RuntimeError("Local verifier stopped")
        output = json.loads(response)["output"]
        emit("provider.batch", logging.DEBUG, provider="verifier")
        return output
