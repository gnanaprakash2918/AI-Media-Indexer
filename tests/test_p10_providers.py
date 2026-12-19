import asyncio

import pytest

from indexer.providers.registry import Pool


async def test_lazy():
    pool = Pool()
    calls = []

    async def load():
        calls.append(1)
        await asyncio.sleep(0.01)
        return object()

    with pytest.raises(PermissionError):
        await pool.get("image", load, authorized=False, needed=True)
    assert await pool.get("asr", load, authorized=True, needed=False) is None
    assert not calls
    owners = await asyncio.gather(
        *(pool.get("model", load, authorized=True, needed=True) for _ in range(100))
    )
    assert len(set(owners)) == len(calls) == 1
