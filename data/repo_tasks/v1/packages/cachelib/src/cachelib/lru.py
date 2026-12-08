from collections import OrderedDict

from .stats import Stats


class LRUCache:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data = OrderedDict()
        self.stats = Stats()

    def get_item(self, key, default=None):
        if key in self._data:
            self._data.move_to_end(key)
            self.stats.record_hit()
            return self._data[key]
        self.stats.record_miss()
        return default

    def put(self, key, value):
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)
            self.stats.record_eviction()

    def keys(self):
        return list(self._data)

    def __len__(self):
        return len(self._data)
