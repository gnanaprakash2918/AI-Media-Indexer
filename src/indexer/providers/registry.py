import asyncio
import hashlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field

from indexer.domain.types import ID, ModelKey, Positive, Scope


class Manifest(ModelKey):
    repo_or_local_id: ID
    artifact_digest: str = Field(pattern="^[0-9a-f]{64}$")
    dtype: ID
    dimensions: Positive | None
    metric: Literal["cosine", "dot", "euclidean"] | None
    sample_rate: Positive | None
    language_tasks: tuple[ID, ...]
    license_ref: ID
    supported_devices: tuple[ID, ...]
    batch_cap: Positive
    memory_limit: Positive
    max_latency_ms: Positive
    remote_allowed: bool = False
    calibration_id: ID

    def check(self, root: Path) -> Path:
        path = (root / self.repo_or_local_id).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Artifact outside root")
        with path.open("rb") as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != self.artifact_digest:
                raise ValueError("Artifact mismatch")
        return path


class Context(Scope):
    epoch: int
    purpose: ID
    trace_id: ID
    deadline: float
    max_bytes: Positive
    cancelled: bool = False


class Provider(Protocol):
    async def load(self, manifest: Manifest, device: str) -> None: ...
    def infer(self, batch: dict[str, bytes], ctx: Context) -> AsyncIterator[tuple[str, object]]: ...
    async def close(self) -> None: ...


class Pool:
    def __init__(self):
        self.locks: dict[str, asyncio.Lock] = {}
        self.owners: dict[str, Provider] = {}
        self.loads = 0
        self.avoided = 0

    async def get(self, key, load, *, authorized, needed):
        if not authorized:
            raise PermissionError
        if not needed:
            self.avoided += 1
            return None
        async with self.locks.setdefault(key, asyncio.Lock()):
            if key not in self.owners:
                self.owners[key] = await load()
                self.loads += 1
            return self.owners[key]


async def checked(provider: Provider, batch: dict[str, bytes], context: Context):
    if context.cancelled or sum(map(len, batch.values())) > context.max_bytes:
        raise PermissionError
    if not batch:
        return {}
    # timeout_at only delivers cancellation on the next event-loop iteration.
    # An immediate provider can finish a whole batch without yielding control.
    clock = asyncio.get_running_loop().time
    if clock() >= context.deadline:
        raise TimeoutError
    results = {}
    async with asyncio.timeout_at(context.deadline):
        async for key, result in provider.infer(batch, context):
            if clock() >= context.deadline:
                raise TimeoutError
            if key not in batch or key in results:
                raise ValueError("Unbound result")
            results[key] = result
    if clock() >= context.deadline:
        raise TimeoutError
    if results.keys() != batch.keys():
        raise ValueError("Partial response")
    return results
