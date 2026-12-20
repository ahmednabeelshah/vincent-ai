"""Opt-in exact-byte cache for immutable public model revisions.
No model math changes. Cache only exact requested ranges; no speculative downloads.
"""
import hashlib
import os
import re
import tempfile
import threading
from collections import OrderedDict

class RangeCache:
    def __init__(self, client, directory, budget):
        if not re.fullmatch(r"[0-9a-f]{40}", client.revision):
            raise ValueError("immutable revision required")
        if budget < 0:
            raise ValueError("negative cache budget")
        self.client = client
        self.directory = tempfile.TemporaryDirectory(dir=directory)
        self.budget = budget
        self.used = self.hits = self.saved_bytes = 0
        self.entries = OrderedDict()
        self.lock = threading.RLock()

    def __getattr__(self, name):
        return getattr(self.client, name)

    def get_range(self, fname, start, length):
        if start < 0 or length <= 0:
            raise ValueError("invalid range")
        key = (fname, start, length)
        with self.lock:
            entry = self.entries.pop(key, None)
            if entry:
                path, digest = entry
                try:
                    with open(path, "rb") as f:
                        data = f.read(length + 1)
                    if len(data) == length and hashlib.sha256(data).digest() == digest:
                        self.entries[key] = entry
                        self.hits += 1
                        self.saved_bytes += length
                        return bytearray(data)
                except OSError:
                    pass
                self.used -= length
                if os.path.exists(path):
                    os.unlink(path)
        data = self.client.get_range(fname, start, length)
        if len(data) != length:
            raise IOError("short range")
        if length <= self.budget:
            with self.lock:
                if key not in self.entries:
                    while self.used + length > self.budget:
                        old, (path, _) = self.entries.popitem(last=False)
                        os.unlink(path)
                        self.used -= old[2]
                    with tempfile.NamedTemporaryFile(dir=self.directory.name, delete=False) as f:
                        f.write(data)
                        path = f.name
                    self.entries[key] = (path, hashlib.sha256(data).digest())
                    self.used += length
        return bytearray(data)

    def close(self):
        with self.lock:
            self.directory.cleanup()
            self.entries.clear()
            self.used = 0
