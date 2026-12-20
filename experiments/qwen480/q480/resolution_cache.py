"""Lossless metadata single-flight for concurrent official shard readers."""
from concurrent.futures import Future
import threading
import time


class ResolutionCache:
    """Share only in-flight verified resolutions; never share weight buffers."""
    def __init__(self, clock=time.time):
        self.clock = clock
        self.lock = threading.Lock()
        self.entries = {}
        self.pending = {}
        self.coalesced = 0

    def lookup(self, name, resolver, *, force=False):
        with self.lock:
            flight = self.pending.get(name)
            leader = flight is None
            if leader:
                hit = self.entries.get(name)
                if hit is not None and not force and self.clock() < hit["expires"]:
                    return hit
                flight = self.pending[name] = Future()
            else:
                self.coalesced += 1
        if not leader:
            return flight.result()
        try:
            # The original resolver retains revision, size and HTTPS validation.
            result = resolver(name)
            with self.lock:
                self.entries[name] = result
                flight.set_result(result)
                del self.pending[name]
            return result
        except BaseException as exc:
            with self.lock:
                # Do not resurrect an older signed URL after failed refresh.
                self.entries.pop(name, None)
                flight.set_exception(exc)
                del self.pending[name]
            raise

    def snapshot(self):
        with self.lock:
            return {"coalesced_resolutions": self.coalesced,
                    "pending_resolutions": len(self.pending)}
