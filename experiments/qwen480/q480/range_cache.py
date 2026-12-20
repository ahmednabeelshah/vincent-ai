"""Process-local, exact-byte cache; no model math or source changes."""
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path


def admit_shared_ram_mib(mib):
    """Admission for this reviewed public CPU research configuration only."""
    if not isinstance(mib, int) or not 0 <= mib <= 512:
        raise ValueError("shared RAM cache must be between 0 and 512 MiB")
    if not mib:
        return 0
    available = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    if available is None:
        raise RuntimeError("RAM headroom not verifiable")
    # Standard Linux runners use cgroup v2; honor their stricter limit if present.
    limit_path = Path("/sys/fs/cgroup/memory.max")
    current_path = Path("/sys/fs/cgroup/memory.current")
    if limit_path.exists():
        limit = limit_path.read_text().strip()
        if limit != "max":
            available = min(available, max(0, int(limit) - int(current_path.read_text().strip())))
    budget = mib << 20
    if available < (2 << 30) + 2 * budget:
        raise RuntimeError("insufficient RAM headroom for cache and hit copies")
    return budget


class RangeCache:
    def __init__(self, client, directory, budget, reserve=1 << 30, admission="all", probation_limit=8192, ram_budget=0):
        if not re.fullmatch(r"[0-9a-f]{40}", client.revision):
            raise ValueError("immutable revision required")
        if not isinstance(budget, int) or budget < 0 or reserve < 0:
            raise ValueError("invalid disk cache budget")
        if admission not in ("all", "shared-only", "repeat") or not isinstance(probation_limit, int) or probation_limit < 1:
            raise ValueError("invalid cache admission policy")
        if not isinstance(ram_budget, int) or ram_budget < 0:
            raise ValueError("invalid shared RAM cache budget")
        self.ram_budget = ram_budget
        self.ram_entries = {}
        self.ram_used = self.ram_hits = self.ram_bytes_saved = 0
        self.ram_read_ns = self.ram_write_ns = 0
        self.admission = admission
        self.probation_limit = probation_limit
        self.probation = OrderedDict()
        self.bypassed_bytes = self.bypasses = self.bytes_written = 0
        self.disk_read_ns = self.disk_write_ns = 0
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
            memory = self.ram_entries.get(key)
            if memory is not None:
                stored, digest = memory
                tick = time.perf_counter_ns()
                try:
                    if len(stored) == length and hashlib.sha256(stored).digest() == digest:
                        # Never expose the immutable cached copy to torch.frombuffer.
                        data = bytearray(stored)
                        self.ram_hits += 1
                        self.ram_bytes_saved += length
                        self.hits += 1
                        self.saved_bytes += length
                        return data
                finally:
                    self.ram_read_ns += time.perf_counter_ns() - tick
                self.ram_entries.pop(key)
                self.ram_used -= length
                self.corruptions += 1
            entry = self.entries.get(key)
            if entry:
                path, digest = entry
                tick = time.perf_counter_ns()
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
                finally:
                    self.disk_read_ns += time.perf_counter_ns() - tick
                self.corruptions += 1
                self._remove(key)
            self.misses += 1
        data = self._fetch(fname, start, length)
        with self.lock:
            self._check(start, length)
            if key in self.entries or key in self.ram_entries:
                return data
            # A bounded immutable RAM tier is shared-weight only. Never evict
            # resident shared tensors to admit one-use expert ranges.
            if stable and self.ram_used + length <= self.ram_budget:
                tick = time.perf_counter_ns()
                try:
                    frozen = bytes(data)
                    self.ram_entries[key] = (frozen, hashlib.sha256(frozen).digest())
                    self.ram_used += length
                    self.probation.pop(key, None)
                    return data
                except MemoryError:
                    self.errors += 1
                finally:
                    self.ram_write_ns += time.perf_counter_ns() - tick
            if self.disabled:
                return data
            if not stable and self.admission != "all":
                seen = key in self.probation
                if self.admission == "repeat" and not seen:
                    self.probation[key] = None
                    if len(self.probation) > self.probation_limit:
                        self.probation.popitem(last=False)
                if self.admission == "shared-only" or not seen:
                    self.bypasses += 1
                    self.bypassed_bytes += length
                    return data
                self.probation.pop(key, None)
            else:
                self.probation.pop(key, None)
            if length > self.budget:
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
            tick = time.perf_counter_ns()
            try:
                with tempfile.NamedTemporaryFile(dir=self.directory.name, delete=False) as f:
                    path = f.name
                    if f.write(data) != length:
                        raise IOError("short cache write")
                self.entries[key] = (path, hashlib.sha256(data).digest())
                if stable:
                    self.stable.add(key)
                self.used += length
                self.bytes_written += length
            except OSError:
                self.errors += 1
                self.disabled = True
                if path is not None:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
            finally:
                self.disk_write_ns += time.perf_counter_ns() - tick
        return data

    def snapshot(self):
        with self.lock:
            return {"ram_budget": self.ram_budget, "ram_used": self.ram_used,
                    "ram_hits": self.ram_hits, "ram_bytes_saved": self.ram_bytes_saved,
                    "ram_read_ns": self.ram_read_ns, "ram_write_ns": self.ram_write_ns,
                    "admission": self.admission, "probation_entries": len(self.probation),
                    "bypasses": self.bypasses, "bypassed_bytes": self.bypassed_bytes,
                    "bytes_written": self.bytes_written, "disk_read_ns": self.disk_read_ns,
                    "disk_write_ns": self.disk_write_ns,
                    "requested_budget": self.requested_budget, "budget": self.budget,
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
            self.probation.clear()
            self.ram_entries.clear()
            self.ram_used = 0
            self.used = 0
