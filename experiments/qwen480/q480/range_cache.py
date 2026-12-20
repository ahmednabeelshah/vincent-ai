"""Process-local, exact-byte cache; no model math or source changes."""
import hashlib
import os
import re
import shutil
import tempfile
import threading
from collections import OrderedDict


class RangeCache:
    def __init__(self, client, directory, budget, reserve=1 << 30):
        if not re.fullmatch(r"[0-9a-f]{40}", client.revision):
            raise ValueError("immutable revision required")
        if not isinstance(budget, int) or budget < 0 or reserve < 0:
            raise ValueError("invalid disk cache budget")
        self.client = client
        self.directory = tempfile.TemporaryDirectory(dir=directory)
        self.reserve = reserve
        self.budget = min(budget, max(0, shutil.disk_usage(self.directory.name).free - reserve))
        self.requested_budget = budget
        self.used = self.hits = self.saved_bytes = self.misses = 0
        self.evictions = self.corruptions = self.errors = self.fresh_reads = 0
        self.entries = OrderedDict()
        self.stable = set()
        self.closed = False
        self.disabled = False
        self.lock = threading.RLock()
        self.identity = (client.revision, getattr(client, "repo", None), getattr(client, "base", None))

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _check(self, start, length):
        if self.closed:
            raise RuntimeError("cache closed")
        if self.identity != (self.client.revision, getattr(self.client, "repo", None), getattr(self.client, "base", None)):
            raise ValueError("model source changed")
        if start < 0 or length <= 0:
            raise ValueError("invalid range")

    def _remove(self, key):
        path, _ = self.entries.pop(key)
        self.stable.discard(key)
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            # An orphaned file still occupies disk; stop admitting bytes.
            self.disabled = True
            self.errors += 1
        self.used -= key[2]

    def _fetch(self, fname, start, length):
        data = self.client.get_range(fname, start, length)
        if len(data) != length:
            raise IOError("short range")
        return data if isinstance(data, bytearray) else bytearray(data)

    def get_range_fresh(self, fname, start, length):
        """Independent transport read; never serve or populate the cache."""
        with self.lock:
            self._check(start, length)
            self.fresh_reads += 1
        self.client.resolve(fname, force=True)
        return self._fetch(fname, start, length)

    def get_range(self, fname, start, length):
        return self.get_range_with_priority(fname, start, length, stable=False)

    def get_range_with_priority(self, fname, start, length, *, stable=False):
        key = (fname, start, length)
        with self.lock:
            self._check(start, length)
            entry = self.entries.get(key)
            if entry:
                path, digest = entry
                try:
                    data = bytearray(length)
                    with open(path, "rb") as f:
                        n = f.readinto(data)
                        extra = f.read(1)
                    if n == length and not extra and hashlib.sha256(data).digest() == digest:
                        self.entries.move_to_end(key)
                        if stable:
                            self.stable.add(key)
                        self.hits += 1
                        self.saved_bytes += length
                        return data
                except OSError:
                    pass
                self.corruptions += 1
                self._remove(key)
            self.misses += 1
        data = self._fetch(fname, start, length)
        with self.lock:
            self._check(start, length)
            if key in self.entries or self.disabled or length > self.budget:
                return data
            # Retain fixed, shared attention/router/head ranges across token
            # sweeps. Expert traffic may use remaining space but cannot evict
            # stable ranges. Do not cycle stable ranges when they exceed disk.
            try:
                free = shutil.disk_usage(self.directory.name).free
            except OSError:
                self.disabled = True
                self.errors += 1
                return data
            while self.used + length > self.budget or free < length + self.reserve:
                victim = next((k for k in self.entries if k not in self.stable), None)
                if victim is None:
                    return data
                self._remove(victim)
                self.evictions += 1
                if self.disabled:
                    return data
                try:
                    free = shutil.disk_usage(self.directory.name).free
                except OSError:
                    self.disabled = True
                    self.errors += 1
                    return data
            path = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.directory.name, delete=False) as f:
                    path = f.name
                    if f.write(data) != length:
                        raise IOError("short cache write")
                self.entries[key] = (path, hashlib.sha256(data).digest())
                if stable:
                    self.stable.add(key)
                self.used += length
            except OSError:
                self.errors += 1
                self.disabled = True
                if path is not None:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
        return data

    def snapshot(self):
        with self.lock:
            return {"requested_budget": self.requested_budget, "budget": self.budget,
                    "used": self.used, "stable_bytes": sum(k[2] for k in self.stable),
                    "hits": self.hits, "misses": self.misses, "saved_bytes": self.saved_bytes,
                    "evictions": self.evictions, "corruptions": self.corruptions,
                    "errors": self.errors, "fresh_reads": self.fresh_reads,
                    "disabled": self.disabled}

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.directory.cleanup()
            self.entries.clear()
            self.stable.clear()
            self.used = 0
