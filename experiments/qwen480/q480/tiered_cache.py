"""Bounded lossless tiering and exact in-flight range deduplication.
The pinned shared and expert partitions are independent, so a streaming sweep
cannot evict its own early-layer experts before reaching the next token.
Only the selected original BF16 bytes are cached; model arithmetic is unchanged.
"""
import shutil
import threading
from concurrent.futures import Future

from .range_cache import RangeCache


class TieredRangeCache(RangeCache):
    # Stable per-expert range boundaries avoid route-dependent cache misses.
    expert_stable_ranges = True
    def __init__(self, client, directory, *, shared_bytes, expert_bytes,
                 ram_bytes=0, expert_min_bytes=16 << 20, reserve=1 << 30):
        if any(type(n) is not int or n < 0 for n in (shared_bytes, expert_bytes, ram_bytes, reserve)):
            raise ValueError("cache budget")
        if type(expert_min_bytes) is not int or expert_min_bytes <= 0:
            raise ValueError("expert range threshold")
        if shutil.disk_usage(directory).free < shared_bytes + expert_bytes + reserve:
            raise OSError("insufficient disk for independent cache partitions")
        self.client = client
        self.shared = RangeCache(client, directory, shared_bytes, reserve=reserve,
                                 admission="shared-only", ram_budget=ram_bytes)
        self.experts = RangeCache(client, directory, expert_bytes, reserve=reserve,
                                  admission="shared-only")
        self.expert_min_bytes = expert_min_bytes
        self.guard = threading.Lock()
        self.inflight = {}
        self.waiters = {}
        self.coalesced = self.coalesced_bytes = 0
        self.closed = False

    def get_range_with_priority(self, fname, start, length, *, stable=False):
        key = (fname, start, length)
        with self.guard:
            if self.closed:
                raise RuntimeError("cache closed")
            future = self.inflight.get(key)
            leader = future is None
            if leader:
                future = self.inflight[key] = Future()
                self.waiters[key] = 0
            else:
                self.waiters[key] += 1
                self.coalesced += 1
                self.coalesced_bytes += length
        if not leader:
            return bytearray(future.result())
        try:
            # Treat expert bytes as stable only *within the separate expert
            # partition*. This pins first admitted exact ranges, no churn.
            if stable:
                data = self.shared.get_range_with_priority(fname, start, length, stable=True)
            elif length >= self.expert_min_bytes:
                data = self.experts.get_range_with_priority(fname, start, length, stable=True)
            else:
                data = self.shared.get_range_with_priority(fname, start, length, stable=False)
            with self.guard:
                # The leader returns its original writable buffer. Waiters
                # obtain individually writable copies of immutable bytes.
                if self.waiters[key]:
                    future.set_result(bytes(data))
                else:
                    future.set_result(None)
                self.inflight.pop(key)
                self.waiters.pop(key)
            return data
        except BaseException as exc:
            with self.guard:
                future.set_exception(exc)
                self.inflight.pop(key, None)
                self.waiters.pop(key, None)
            raise

    def get_range_fresh(self, fname, start, length):
        return self.shared.get_range_fresh(fname, start, length)

    def snapshot(self):
        with self.guard:
            return {"shared": self.shared.snapshot(), "experts": self.experts.snapshot(),
                    "coalesced_requests": self.coalesced, "coalesced_bytes": self.coalesced_bytes,
                    "inflight": len(self.inflight)}

    def close(self):
        with self.guard:
            if self.inflight:
                raise RuntimeError("close before transport futures drain")
            self.closed = True
        self.shared.close()
        self.experts.close()
