from collections import Counter
from contextlib import contextmanager
from threading import Lock


class Budget:
    def __init__(self, capacity, reserved, tenant_cap):
        if not 0 <= reserved < capacity or not 0 < tenant_cap <= capacity:
            raise ValueError
        self.capacity = capacity
        self.reserved = reserved
        self.tenant_cap = tenant_cap
        self.lock = Lock()
        self.used = 0
        self.by_tenant: Counter[str] = Counter()

    @contextmanager
    def reserve(self, tenant, size, interactive=False):
        if size <= 0:
            raise ValueError
        with self.lock:
            limit = self.capacity if interactive else self.capacity - self.reserved
            if self.used + size > limit or self.by_tenant[tenant] + size > self.tenant_cap:
                raise BufferError("No capacity")
            self.used += size
            self.by_tenant[tenant] += size
        try:
            yield
        finally:
            with self.lock:
                self.used -= size
                self.by_tenant[tenant] -= size
                if self.by_tenant[tenant] == 0:
                    del self.by_tenant[tenant]
