from cachelib import ManualClock, TTLCache


def test_boundary():
    clock = ManualClock()
    cache = TTLCache(4, 10, clock=clock)
    cache.put("a", 1)
    out = []
    for step in (9.5, 0.5, 1):
        clock.advance(step)
        out.append(cache.get_item("a", "gone"))
    return out


def test_removed_and_counted_as_miss():
    clock = ManualClock(100)
    cache = TTLCache(4, 5, clock=clock)
    cache.put("a", "x")
    cache.put("b", "y")
    cache.get_item("a")
    clock.advance(5)
    out = [cache.get_item("a", "-"), len(cache), cache.get_item("b", "-"), len(cache)]
    cache.put("c", "z")
    out += [cache.get_item("c"), cache.stats.snapshot()]
    return out


def test_lru_eviction_unchanged():
    clock = ManualClock()
    cache = TTLCache(2, 100, clock=clock)
    cache.put(1, "one")
    cache.put(2, "two")
    cache.get_item(1)
    cache.put(3, "three")
    return [cache.get_item(2, "evicted"), cache.get_item(1), cache.get_item(3), cache.stats.snapshot()]
