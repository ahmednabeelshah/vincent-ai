from .clock import monotonic
from .lru import LRUCache


class TTLCache:
    """LRU cache whose entries expire ``ttl`` seconds after they were written."""

    def __init__(self, capacity, ttl, clock=monotonic):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self.ttl = ttl
        self._clock = clock
        self._lru = LRUCache(capacity)
        self.stats = self._lru.stats

    def put(self, key, value):
        self._lru.put(key, (self._clock() + self.ttl, value))

    def get_item(self, key, default=None):
        entry = self._lru.get_item(key)
        if entry is None:
            return default
        expires, value = entry
        if self._clock() > expires:
            return default
        return value

    def __len__(self):
        return len(self._lru)
