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


def test_class_contract_detects_reconstructed_behavior(tmp_path, monkeypatch):
    import hashlib
    import inspect
    import json
    import os

    import pytest

    from vincent.code_checks import check_source, load_contract

    request = "Implement an LRU cache with per-entry TTL and an injectable clock."
    contract = {
        "entry_point": "ObservedCacheAlgorithm",
        "cases": [
            {"args": [2], "clock": True, "operations": [
                {"method": "put", "args": ["item", 7, 5]},
                {"method": "get", "args": ["item"], "at": 4},
                {"method": "get", "args": ["item"], "at": 5},
            ], "expected": [None, 7, None]},
            {"args": [2], "clock": True, "operations": [
                {"method": "put", "args": ["live", 2, 30]},
                {"method": "put", "args": ["expired", 8, 1]},
                {"method": "put", "args": ["new", 3, 30], "at": 2},
                {"method": "get", "args": ["live"]},
            ], "expected": [None, None, None, 2]},
        ],
    }
    path = tmp_path / "contracts.json"
    path.write_text(json.dumps({hashlib.sha256(request.encode()).hexdigest(): contract}))
    monkeypatch.setenv("VINCENT_CODE_CONTRACTS", str(path))
    source = "from collections import OrderedDict\n" + inspect.getsource(ObservedCacheAlgorithm)
    fixed = source.replace("self.clock() > expiration", "self.clock() >= expiration").replace(
        "        if len(self.entries) > self.capacity:\n            self.entries.popitem(last=False)\n", ""
    ) + "        if len(self.entries) > self.capacity:\n            self.entries.popitem(last=False)\n"
    loaded = load_contract(request)
    assert loaded is not None
    result = check_source(fixed, loaded, 5)
    if result.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(result.detail)
    assert result.status == "passed", result.detail
    for case in loaded[1]:
        assert check_source(source, (loaded[0], [case], loaded[2]), 5).status == "failed"
