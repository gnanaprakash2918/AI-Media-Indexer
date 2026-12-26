import asyncio
import time
from heapq import heappop, heappush
from itertools import count

import av


class Replay:
    def __init__(self, max_bytes=128 * 1024**2, *, on_gap=None):
        if max_bytes <= 0:
            raise ValueError
        self.limit = max_bytes
        self.bytes = 0
        self.latest = 0
        self.ring: dict[tuple, tuple[int, bytes]] = {}
        self._by_time: list[tuple[int, int, tuple]] = []
        self._arrival = count()
        self.gap = False
        self.on_gap = on_gap

    def _lost(self, key, elapsed, reason):
        self.gap = True
        # A caller can record identity and event time without growing this ring.
        if self.on_gap is not None:
            self.on_gap(key, elapsed, reason)

    def accept(self, continuity, sequence, elapsed, data):
        key = continuity, sequence
        if key in self.ring:
            if self.ring[key] != (elapsed, data):
                raise ValueError("Conflicting packet")
            return False
        if not data or len(data) > self.limit or elapsed < self.latest - 2000:
            reason = "empty" if not data else "oversize" if len(data) > self.limit else "late"
            self._lost(key, elapsed, reason)
            return False
        self.latest = max(self.latest, elapsed)
        # Late packets can be older than the first arrival, including under byte pressure.
        # The arrival counter breaks ties without comparing unrelated continuity IDs.
        self.ring[key] = (elapsed, data)
        self.bytes += len(data)
        heappush(self._by_time, (elapsed, next(self._arrival), key))
        while self.bytes > self.limit or self._by_time[0][0] < self.latest - 30000:
            old, _, expired = heappop(self._by_time)
            _, packet = self.ring.pop(expired)
            self.bytes -= len(packet)
            if old >= self.latest - 30000:
                self._lost(expired, old, "capacity")
        return key in self.ring

    def watermark(self, reviewed_through):
        if reviewed_through is None:
            return None
        return min(reviewed_through, max(0, self.latest - 2000))


async def paced_file(path, speed=1):
    if speed not in (1, 2, 4):
        raise ValueError
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        start = time.monotonic()
        origin = container.start_time or 0
        for sequence, packet in enumerate(container.demux()):
            if packet.pts is None or packet.time_base is None:
                continue
            elapsed = round(packet.pts * packet.time_base * 1000 - origin / 1000)
            await asyncio.sleep(max(0, start + elapsed / (speed * 1000) - time.monotonic()))
            yield sequence, elapsed, bytes(packet)
