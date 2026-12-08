from cachelib import LRUCache, ManualClock, TTLCache, memoize


def test_names():
    return [[name for name in ("get", "get_item") if hasattr(cls, name)] for cls in (LRUCache, TTLCache)]


def test_lru_behaviour():
    cache = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")
    cache.put("c", 3)
    return [cache.keys(), cache.get("b", "none"), cache.get("a"), cache.stats.snapshot()]


def test_ttl_and_memoize():
    clock = ManualClock()
    ttl = TTLCache(3, 10, clock=clock)
    ttl.put("k", "v")
    clock.advance(3)
    first = ttl.get("k")
    calls = []

    @memoize(LRUCache(8))
    def square(x):
        calls.append(x)
        return x * x
    values = [square(3), square(4), square(3)]
    return [first, values, calls, square.cache.stats.snapshot()]
