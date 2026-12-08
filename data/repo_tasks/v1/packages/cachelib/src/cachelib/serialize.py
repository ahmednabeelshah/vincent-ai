import json


def dump_entries(cache):
    """Serialize the keys of an LRU cache in recency order (oldest first)."""
    return json.dumps({"capacity": cache.capacity, "keys": [repr(key) for key in cache.keys()]})


def describe(cache):
    info = json.loads(dump_entries(cache))
    return f"{len(info['keys'])}/{info['capacity']} entries"
