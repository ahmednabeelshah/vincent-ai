"""Reproduce the reported TTL failures using the recovered algorithm description."""
from collections import OrderedDict


class Clock:
    now = 0

    def __call__(self):
        return self.now


class ObservedCacheAlgorithm:
    """Minimal reconstruction of the reported expiry comparator and eviction order."""

    def __init__(self, capacity, clock):
        self.capacity, self.clock = capacity, clock
        self.entries = OrderedDict()
        self.scanned = 0

    def get(self, key):
        if key not in self.entries:
            return None
        value, expiration = self.entries[key]
        if self.clock() > expiration:
            del self.entries[key]
            return None
        self.entries.move_to_end(key)
        return value

    def put(self, key, value, ttl):
        self.entries[key] = (value, self.clock() + ttl)
        self.entries.move_to_end(key)
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        expired = []
        for key, (_, expiration) in self.entries.items():
            self.scanned += 1
            if self.clock() > expiration:
                expired.append(key)
        for key in expired:
            del self.entries[key]


def expiry_boundary(cache, clock):
    cache.put("item", 7, 5)
    clock.now = 4
    before = cache.get("item")
    clock.now = 5
    return before, cache.get("item")


def eviction_with_expired_mru(cache, clock):
    cache.put("live", 2, 30)
    cache.put("expired", 8, 1)
    clock.now = 2
    cache.put("new", 3, 30)
    return cache.get("live"), cache.get("expired"), cache.get("new")


def test_reproduces_exact_expiration_boundary():
    clock = Clock()
    expected = (7, None)
    observed = expiry_boundary(ObservedCacheAlgorithm(2, clock), clock)
    assert observed == (7, 7) and observed != expected


def test_reproduces_eviction_of_live_lru_before_expired_mru():
    clock = Clock()
    expected = (2, None, 3)
    observed = eviction_with_expired_mru(ObservedCacheAlgorithm(2, clock), clock)
    assert observed == (None, None, 3) and observed != expected


def test_reproduces_linear_put_cleanup_work():
    def work(capacity):
        cache = ObservedCacheAlgorithm(capacity, Clock())
        for key in range(capacity - 1):
            cache.put(key, key, 100)
        cache.scanned = 0
        cache.put("new", 1, 100)
        return cache.scanned

    assert work(32) == 32
    assert work(256) == 256
