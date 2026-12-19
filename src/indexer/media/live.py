import asyncio
import time
from collections import OrderedDict

import av


class Replay:
    def __init__(self, max_bytes=128 * 1024**2):
        if max_bytes <= 0:
            raise ValueError
        self.limit = max_bytes
        self.bytes = 0
        self.latest = 0
        self.ring: OrderedDict[tuple, tuple[int, bytes]] = OrderedDict()
        self.gap = False

    def accept(self, continuity, sequence, elapsed, data):
        key = continuity, sequence
        if key in self.ring:
            if self.ring[key] != (elapsed, data):
                raise ValueError("Conflicting packet")
            return False
        if len(data) > self.limit or elapsed < self.latest - 2000:
            self.gap = True
            return False
        self.latest = max(self.latest, elapsed)
        while self.ring and (
            self.bytes + len(data) > self.limit
            or next(iter(self.ring.values()))[0] < self.latest - 30000
        ):
            _, (old, packet) = self.ring.popitem(last=False)
            self.bytes -= len(packet)
            if old >= self.latest - 30000:
                self.gap = True
        self.ring[key] = (elapsed, data)
        self.bytes += len(data)
        return True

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
