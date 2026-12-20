"""HTTP byte-range tensor retrieval for safetensors shards with integrity accounting."""
import hashlib
import http.client
import json
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch

from q480 import MODEL_REPO, PINNED_REVISION
from q480.range_cache import RangeCache
from q480.resolution_cache import ResolutionCache
from q480.range_plan import stable_groups

DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8, "I32": 4, "U8": 1, "I8": 1, "BOOL": 1}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ByteBudgetExceeded(RuntimeError):
    """Raised before a request/read would exceed the configured response-body budget."""


class Accounting:
    """Thread-safe response-body accounting with concurrent byte reservations."""

    def __init__(self, max_bytes=0):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        self.lock = threading.Lock()
        self.bytes = 0
        self.reserved_bytes = 0
        self.max_bytes = max_bytes or None
        self.requests = 0
        self.retries = 0
        self.net_seconds = 0.0
        self.resolves = 0

    def reserve(self, nbytes):
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("invalid byte reservation")
        with self.lock:
            if self.max_bytes is not None and self.bytes + self.reserved_bytes + nbytes > self.max_bytes:
                raise ByteBudgetExceeded("response-body byte budget would be exceeded")
            self.reserved_bytes += nbytes

    def consume(self, nbytes):
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("invalid consumed byte count")
        with self.lock:
            if nbytes > self.reserved_bytes:
                raise RuntimeError("response body exceeded reserved byte count")
            self.reserved_bytes -= nbytes
            self.bytes += nbytes

    def release(self, nbytes):
        if type(nbytes) is not int or nbytes < 0:
            raise ValueError("invalid released byte count")
        with self.lock:
            if nbytes > self.reserved_bytes:
                raise RuntimeError("released more bytes than reserved")
            self.reserved_bytes -= nbytes

    def begin_request(self):
        with self.lock:
            self.requests += 1

    def finish_request(self, secs):
        with self.lock:
            self.net_seconds += secs

    def snapshot(self):
        with self.lock:
            return {
                "bytes": self.bytes,
                "response_body_bytes": self.bytes,
                "max_response_body_bytes": self.max_bytes,
                "remaining_response_body_bytes": None if self.max_bytes is None else max(0, self.max_bytes - self.bytes - self.reserved_bytes),
                "reserved_response_body_bytes": self.reserved_bytes,
                "requests": self.requests,
                "retries": self.retries,
                "resolves": self.resolves,
                "net_seconds_summed_over_threads": round(self.net_seconds, 3),
            }


class RangeClient:
    """Resolves <base>/resolve/<revision>/<file>, caches the signed CDN URL, issues Range GETs."""

    def __init__(self, base_url, repo, revision, acct=None, timeout=180, max_retries=6, ua="vincent-research-range-client/1"):
        self.base = base_url.rstrip("/")
        self.repo = repo
        self.revision = revision
        if repo == MODEL_REPO and (self.base != "https://huggingface.co" or revision != PINNED_REVISION):
            raise ValueError("official model must use its pinned public source")
        self.acct = acct or Accounting()
        self.timeout = timeout
        self.max_retries = max_retries
        self.ua = ua
        self._resolutions = ResolutionCache()
        self._plain = urllib.request.build_opener(_NoRedirect)

    def url(self, fname):
        return f"{self.base}/{self.repo}/resolve/{self.revision}/{fname}"

    def resolve(self, fname, force=False):
        return self._resolutions.lookup(fname, self._resolve_verified, force=force)

    def _resolve_verified(self, fname):
        url = self.url(fname)
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": self.ua})
        meta = {}
        try:
            with self._plain.open(req, timeout=self.timeout) as resp:
                hdr = resp.headers
                direct = url
        except urllib.error.HTTPError as e:
            try:
                if e.code not in (301, 302, 303, 307, 308):
                    raise
                hdr = e.headers
                if not hdr.get("Location"):
                    raise IOError("missing redirect location")
                direct = urllib.parse.urljoin(url, hdr["Location"])
            finally:
                e.close()
        meta["x_linked_size"] = hdr.get("x-linked-size")
        meta["x_linked_etag"] = (hdr.get("x-linked-etag") or "").strip('"')
        meta["x_repo_commit"] = hdr.get("x-repo-commit")
        meta["content_length"] = hdr.get("content-length")
        if self.repo == MODEL_REPO:
            if meta["x_repo_commit"] != self.revision:
                raise IOError("source revision not verified")
            if urllib.parse.urlparse(direct).scheme != "https":
                raise IOError("insecure model redirect")
        # Redirect Content-Length describes the redirect, not the weight file.
        size = meta["x_linked_size"] or (meta["content_length"] if direct == url else None)
        size = int(size) if size is not None else None
        if size is not None and size < 0:
            raise IOError("negative source size")
        rec = {"direct": direct, "size": size, "meta": meta, "expires": time.time() + 15 * 60}
        with self.acct.lock:
            self.acct.resolves += 1
        return rec

    def get_range(self, fname, start, length):
        if start < 0 or length <= 0:
            raise ValueError("invalid range")
        end = start + length - 1
        last = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            reserved = 0
            self.acct.reserve(length + 1)
            reserved = length + 1
            self.acct.begin_request()
            try:
                rec = self.resolve(fname, force=attempt > 0)
                size = rec["size"]
                if size is not None and end >= size:
                    raise IOError("range exceeds source size")
                req = urllib.request.Request(
                    rec["direct"], headers={"Range": f"bytes={start}-{end}", "User-Agent": self.ua,
                                           "Accept-Encoding": "identity"}
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    if self.repo == MODEL_REPO and urllib.parse.urlparse(r.geturl()).scheme != "https":
                        raise IOError("insecure model response")
                    if (r.headers.get("Content-Encoding") or "identity").lower() != "identity":
                        raise IOError("encoded range body")
                    if r.status == 200:
                        # Only a known small file may ignore Range. Reserve the
                        # complete bounded response before reading any body bytes.
                        if size is None or size > (64 << 20):
                            raise IOError("unbounded whole-file response rejected")
                        whole_reservation = size + 1
                        if whole_reservation > reserved:
                            extra = whole_reservation - reserved
                            self.acct.reserve(extra)
                            reserved += extra
                        body = r.read(size + 1)
                        if body:
                            self.acct.consume(len(body))
                            reserved -= len(body)
                        if len(body) != size:
                            raise IOError("whole-file length mismatch")
                        return bytearray(body[start:start + length])
                    if r.status != 206:
                        raise IOError(f"expected 206 got {r.status}")
                    cr = r.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr)
                    if not match:
                        raise IOError("malformed Content-Range")
                    lo, hi, total = map(int, match.groups())
                    if (lo, hi) != (start, end) or total <= end or (size is not None and total != size):
                        raise IOError("Content-Range disagrees with source")
                    declared = r.headers.get("Content-Length")
                    if declared is not None and int(declared) != length:
                        raise IOError("range Content-Length mismatch")
                    buf = bytearray(length)
                    mv = memoryview(buf)
                    got = 0
                    while got < length:
                        n = r.readinto(mv[got:])
                        if not n:
                            break
                        self.acct.consume(n)
                        reserved -= n
                        got += n
                    # The initial length+1 reservation already covers this probe.
                    extra = r.read(1)
                    if extra:
                        self.acct.consume(1)
                        reserved -= 1
                    else:
                        self.acct.release(1)
                        reserved -= 1
                    if got != length or extra:
                        raise IOError("range body length mismatch")
                return buf
            except ByteBudgetExceeded:
                raise
            except (OSError, ValueError, http.client.HTTPException) as exc:
                last = exc
                if attempt + 1 < self.max_retries:
                    with self.acct.lock:
                        self.acct.retries += 1
                    time.sleep(min(30, 1.5 ** attempt))
            finally:
                if reserved:
                    self.acct.release(reserved)
                self.acct.finish_request(time.time() - t0)
        # Do not print signed CDN URLs in diagnostics.
        raise IOError(f"range read failed {fname} {start}+{length}: {type(last).__name__}") from None



def parse_header(client, fname):
    """Returns (header_len, header_dict, file_size). Validates structure and coverage."""
    rec = client.resolve(fname)
    first = bytes(client.get_range(fname, 0, 8))
    (n,) = struct.unpack("<Q", first)
    if n <= 0 or n > 200_000_000:
        raise ValueError(f"{fname}: implausible header length {n}")
    raw = bytes(client.get_range(fname, 8, n))
    try:
        hdr = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"{fname}: unparsable safetensors header: {e}")
    meta = hdr.pop("__metadata__", None)
    base = 8 + n
    size = rec["size"]
    spans = []
    for name, t in hdr.items():
        s, e = t["data_offsets"]
        numel = 1
        for d in t["shape"]:
            numel *= d
        if e - s != numel * DTYPE_BYTES[t["dtype"]]:
            raise ValueError(f"{fname}:{name} size mismatch")
        spans.append((s, e, name))
    spans.sort()
    pos = 0
    for s, e, name in spans:
        if s != pos:
            raise ValueError(f"{fname}: gap or overlap before {name}")
        pos = e
    if size is not None and base + pos != size:
        raise ValueError(f"{fname}: header coverage {base + pos} != file size {size}")
    return {"header_len": n, "tensors": hdr, "file_size": size, "base": base, "metadata": meta,
            "header_sha256": hashlib.sha256(raw).hexdigest()}


class TensorStore:
    """Byte-range tensor retrieval with LRU RAM cache, coalesced ranges and a prefetch pool."""

    def __init__(self, client, weight_map, cache_bytes=3 << 30, workers=4, header_dir=None, verify_double=False, prefetch_window=None):
        self.client = client
        self.weight_map = weight_map
        if cache_bytes < 0:
            raise ValueError("negative RAM cache budget")
        self.cache_bytes = cache_bytes
        self.cache = OrderedDict()
        self.cache_used = 0
        self.lock = threading.RLock()
        if prefetch_window is None:
            prefetch_window = min(2, workers)
        if type(prefetch_window) is not int or not 0 <= prefetch_window <= workers:
            raise ValueError("prefetch window must be between zero and worker count")
        self.prefetch_window = prefetch_window
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.prefetch_jobs = {}  # Future -> immutable tuple of names
        self.prefetch_cancelled = 0
        self.prefetch_skipped = 0
        self.header_dir = header_dir
        self.headers = {}
        self.verify_double = verify_double
        self.ledger = {}  # name -> {"sha256":..., "bytes":...}
        self.pending = {}
        self.hits = 0
        self.misses = 0

    def header(self, shard):
        with self.lock:
            h = self.headers.get(shard)
        if h:
            return h
        path = os.path.join(self.header_dir, shard + ".json") if self.header_dir else None
        # A previous run's JSON is a diagnostic artifact, not an authenticated
        # header. Fetch the pinned header once per process and refresh the artifact.
        h = parse_header(self.client, shard)
        if path:
            os.makedirs(self.header_dir, exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "w") as f:
                json.dump(h, f)
            os.replace(tmp, path)
        with self.lock:
            self.headers[shard] = h
        return h

    def tensor_span(self, name):
        shard = self.weight_map[name]
        h = self.header(shard)
        t = h["tensors"][name]
        s, e = t["data_offsets"]
        return shard, h["base"] + s, e - s, t

    def _fetch_group(self, shard, items):
        """Coalesce sorted spans; tiered caches use route-stable expert keys."""
        out = {}
        if getattr(self.client, "expert_stable_ranges", False):
            groups = stable_groups(items)
        else:
            def legacy_groups():
                i = 0
                while i < len(items):
                    j = i
                    while j + 1 < len(items) and items[j + 1][1] - (items[j][1] + items[j][2]) < (1 << 20):
                        j += 1
                    yield items[i:j + 1]
                    i = j + 1
            groups = legacy_groups()
        for group in groups:
            lo = group[0][1]
            hi = group[-1][1] + group[-1][2]
            if isinstance(self.client, RangeCache):
                stable = all(".mlp.experts." not in item[0] for item in group)
                buf = self.client.get_range_with_priority(shard, lo, hi - lo, stable=stable)
            else:
                buf = self.client.get_range(shard, lo, hi - lo)
            mv = memoryview(buf)
            for name, s, ln, meta in group:
                if lo == s and hi == s + ln:
                    out[name] = (buf, meta)
                else:
                    out[name] = (bytearray(mv[s - lo:s - lo + ln]), meta)
        return out

    def _to_tensor(self, name, buf, meta):
        dt = DTYPES[meta["dtype"]]
        t = torch.frombuffer(buf, dtype=dt).reshape(meta["shape"]) if len(buf) else torch.empty(meta["shape"], dtype=dt)
        return t

    def _load(self, names):
        by_shard = {}
        for n in names:
            shard, s, ln, meta = self.tensor_span(n)
            by_shard.setdefault(shard, []).append((n, s, ln, meta))
        res = {}
        for shard, items in by_shard.items():
            items.sort(key=lambda x: x[1])
            got = self._fetch_group(shard, items)
            for name, (buf, meta) in got.items():
                sha = hashlib.sha256(buf).hexdigest()
                if self.verify_double:
                    _, s, ln, _ = self.tensor_span(name)
                    if isinstance(self.client, RangeCache):
                        buf2 = self.client.get_range_fresh(shard, s, ln)
                    else:
                        self.client.resolve(shard, force=True)
                        buf2 = self.client.get_range(shard, s, ln)
                    if hashlib.sha256(buf2).hexdigest() != sha:
                        raise IOError(f"double-fetch mismatch for {name}")
                with self.lock:
                    self.ledger[name] = {"sha256": sha, "bytes": len(buf)}
                res[name] = self._to_tensor(name, buf, meta)
        return res

    def _insert(self, name, t):
        nb = t.numel() * t.element_size()
        with self.lock:
            if name in self.cache or nb > self.cache_bytes:
                return
            self.cache[name] = t
            self.cache_used += nb
            while self.cache_used > self.cache_bytes and len(self.cache) > 1:
                k, v = next(iter(self.cache.items()))
                if k == name:
                    break
                self.cache.pop(k)
                self.cache_used -= v.numel() * v.element_size()

    def _prefetch_done(self, future):
        # Completed speculative work is admitted to the bounded tensor cache;
        # pending references are then cleared so abandoned lookahead cannot
        # accumulate indefinitely. Demand readers can still reuse cache entries.
        with self.lock:
            names = self.prefetch_jobs.pop(future, ())
            try:
                result = future.result()
            except Exception:
                for name in names:
                    if self.pending.get(name) is future:
                        self.pending.pop(name, None)
                return
            for name in names:
                if self.pending.get(name) is future:
                    self.pending.pop(name, None)
                tensor = result.get(name)
                if tensor is not None:
                    self._insert(name, tensor)

    def prefetch(self, names):
        """Schedule bounded, advisory background loads; demand reads never depend on it."""
        with self.lock:
            self.cancel_stale_prefetch(names)
            names = [n for n in dict.fromkeys(names) if n not in self.cache and n not in self.pending]
            by_shard = {}
            for n in names:
                by_shard.setdefault(self.weight_map[n], []).append(n)
            available = max(0, self.prefetch_window - len(self.prefetch_jobs))
            for shard, ns in by_shard.items():
                if available <= 0:
                    self.prefetch_skipped += len(ns)
                    continue
                fut = self.pool.submit(self._load, ns)
                self.prefetch_jobs[fut] = tuple(ns)
                for n in ns:
                    self.pending[n] = fut
                # Register only after pending is populated: an already-finished
                # future invokes its callback immediately in this thread.
                fut.add_done_callback(self._prefetch_done)
                available -= 1

    def cancel_stale_prefetch(self, keep_names):
        """Cancel queued look-ahead jobs that cannot serve the next demand set."""
        keep = set(keep_names)
        cancelled = 0
        with self.lock:
            for fut, names in list(self.prefetch_jobs.items()):
                if keep.intersection(names):
                    continue
                if fut.cancel():
                    cancelled += 1
                    self.prefetch_jobs.pop(fut, None)
                    for name in names:
                        if self.pending.get(name) is fut:
                            self.pending.pop(name, None)
            self.prefetch_cancelled += cancelled
        return cancelled

    def transport_snapshot(self):
        """Separate transport bytes from unique tensor payload and scheduler state."""
        with self.lock:
            unique = sum(int(row["bytes"]) for row in self.ledger.values())
            tensor_hits = self.hits
            tensor_misses = self.misses
            pending_names = len(self.pending)
            active_prefetch = len(self.prefetch_jobs)
            cancelled = self.prefetch_cancelled
            skipped = self.prefetch_skipped
        acct = self.client.acct.snapshot() if hasattr(self.client, "acct") else {}
        response_body = int(acct.get("response_body_bytes", acct.get("bytes", 0)))
        return {
            "response_body_bytes": response_body,
            "max_response_body_bytes": acct.get("max_response_body_bytes"),
            "remaining_response_body_bytes": acct.get("remaining_response_body_bytes"),
            "unique_tensor_bytes_loaded": unique,
            "response_body_minus_unique_tensor_bytes": max(0, response_body - unique),
            "tensor_cache_hits": tensor_hits,
            "tensor_cache_misses": tensor_misses,
            "pending_tensor_names": pending_names,
            "active_prefetch_jobs": active_prefetch,
            "prefetch_cancelled_jobs": cancelled,
            "prefetch_skipped_names": skipped,
            "range_requests": int(acct.get("requests", 0)),
            "range_retries": int(acct.get("retries", 0)),
            "range_resolution_requests": int(acct.get("resolves", 0)),
            "network_seconds_summed_over_threads": float(acct.get("net_seconds_summed_over_threads", 0.0)),
        }

    def get(self, name):
        return self.get_many([name])[0]

    def get_many(self, names):
        # Demand is mandatory; speculative prefetch is bounded and may be skipped.
        # A demand batch therefore falls back to a direct load when the window is full.
        names = list(names)
        out = {}
        groups = {}
        direct = []
        with self.lock:
            self.prefetch(names)
            for n in dict.fromkeys(names):
                if n in self.cache:
                    self.cache.move_to_end(n)
                    self.hits += 1
                    out[n] = self.cache[n]
                elif n in self.pending:
                    self.misses += 1
                    groups.setdefault(self.pending[n], []).append(n)
                else:
                    self.misses += 1
                    direct.append(n)
        if direct:
            out.update(self._load(direct))
        for fut, requested in groups.items():
            try:
                res = fut.result()
            except Exception:
                with self.lock:
                    for n in [k for k, v in self.pending.items() if v is fut]:
                        self.pending.pop(n, None)
                    self.prefetch_jobs.pop(fut, None)
                raise
            with self.lock:
                for n in requested:
                    out[n] = res[n]
                    if self.pending.get(n) is fut:
                        self.pending.pop(n)
                    self._insert(n, res[n])
                self.prefetch_jobs.pop(fut, None)
        return [out[n] for n in names]

    def drop(self, names):
        with self.lock:
            for n in names:
                v = self.cache.pop(n, None)
                if v is not None:
                    self.cache_used -= v.numel() * v.element_size()

    def get_rows(self, name, rows):
        """Byte-range fetch of selected rows of a 2D tensor (e.g. embedding rows)."""
        shard, s, ln, meta = self.tensor_span(name)
        nrow, ncol = meta["shape"]
        eb = DTYPE_BYTES[meta["dtype"]]
        out = []
        for r in rows:
            if not 0 <= r < nrow:
                raise IndexError("embedding row outside tensor")
            buf = self.client.get_range(shard, s + r * ncol * eb, ncol * eb)
            out.append(torch.frombuffer(buf, dtype=DTYPES[meta["dtype"]]).reshape(1, ncol))
        return torch.cat(out, 0)
