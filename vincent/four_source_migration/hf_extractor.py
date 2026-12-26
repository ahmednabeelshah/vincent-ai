"""Selective HTTP Range extractor for pinned Hugging Face safetensors revisions.

Never downloads full shards. Caches index manifests and shard headers, enforces a
strict byte budget, validates HTTP 206 Content-Range responses, and supports
exponential backoff retries for transient network errors.
"""
from __future__ import annotations

import json
import io
from http.client import IncompleteRead
import math
import os
import tempfile
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .codec import (
    decode_fp8_block_scaled,
    decode_mxfp4_group32,
    decode_tensor,
    sha256_bytes,
)
from .constants import APPROVED_SOURCES, DTYPE_BYTES

_SHARD_RE = re.compile(r"^[A-Za-z0-9._-]+(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors$")
_MAX_INDEX_BYTES = 32 * 1024 * 1024
_MAX_HEADER_BYTES = 16 * 1024 * 1024

# Verified HF paths_info sizes at the immutable approved revisions (2026-12-26).
_PINNED_INDEX_BYTES = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": 7_470_294,
    "zai-org/GLM-5.3": 11_359_251,
    "moonshotai/Kimi-K3.1-Pro": 59_776_878,
    "Qwen/Qwen4-35B-A3B": 150_088,
}
_READ_CHUNK_BYTES = 1024 * 1024


class DownloadBudgetExceeded(RuntimeError):
    """The per-invocation cumulative response-body budget cannot admit more bytes."""


def _check_http_headers(status, hdrs, url, *, max_bytes, expected_status, expected_size, expected_range):
    if status != expected_status:
        raise ValueError(f"Unexpected HTTP {status}, expected {expected_status} for {url}")
    enc = hdrs.get("content-encoding", "identity").lower().strip()
    if enc not in ("", "identity"):
        raise ValueError(f"Disallowed Content-Encoding {enc!r} for {url}")
    if expected_range is not None:
        start, end = expected_range
        match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", hdrs.get("content-range", ""))
        if match is None or int(match.group(1)) <= end:
            raise ValueError(f"Strict Content-Range rejected for {url}")
    length = hdrs.get("content-length")
    if length is None:
        return None
    if not re.fullmatch(r"[0-9]+", length):
        raise ValueError(f"Invalid Content-Length for {url}")
    length = int(length)
    if length > max_bytes or (expected_size is not None and length != expected_size):
        raise ValueError(f"Response length {length} outside pinned/bounded limit for {url}")
    return length


def _write_index_cache(path, raw):
    # Write the full pinned index (not an unverified transformed weight_map).
    # Atomic same-directory replacement; old cache format is deliberately ignored.
    fd, tmp = tempfile.mkstemp(prefix=".index-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)




@dataclass
class ExtractedSlice:
    repo: str
    revision: str
    source_key: str
    row_start: int | None
    row_count: int | None
    col_start: int
    col_count: int | None
    source_dtype: str
    logical_shape: list[int]
    values: list[float]
    raw_sha256s: list[str]
    scale_key: str | None = None
    bytes_downloaded: int = 0


@dataclass
class BudgetTracker:
    limit_bytes: int = 256 * 1024 * 1024
    used_bytes: int = 0
    requests: int = 0
    cache_hits: int = 0
    per_repo_bytes: dict[str, int] = field(default_factory=dict)

    def reserve(self, repo: str, nbytes: int) -> None:
        if nbytes <= 0:
            raise ValueError(f"Invalid range byte count: {nbytes}")
        if self.used_bytes + nbytes > self.limit_bytes:
            raise RuntimeError(
                f"Download byte budget exceeded: {self.used_bytes + nbytes} > {self.limit_bytes}"
            )
        self.used_bytes += nbytes
        self.requests += 1
        self.per_repo_bytes[repo] = self.per_repo_bytes.get(repo, 0) + nbytes


class PinnedHFExtractor:
    """Bounded, pinned-revision HTTP Range reader with optional local cache."""

    def __init__(
        self,
        *,
        budget_bytes: int = 256 * 1024 * 1024,
        cache_dir: Path | None = None,
        timeout: int = 60,
        max_retries: int = 3,
        fetcher: Callable[[str, dict[str, str], int], tuple[int, dict[str, str], bytes]] | None = None,
    ) -> None:
        self.budget = BudgetTracker(limit_bytes=budget_bytes)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self._fetcher = fetcher
        self._index_cache: dict[tuple[str, str], dict[str, str]] = {}
        self._header_cache: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}

    def _validate_pinned(self, repo: str, revision: str) -> str:
        expected = APPROVED_SOURCES.get(repo)
        if expected is None:
            raise PermissionError(f"Source repository not in four-source allowlist: {repo}")
        if revision != expected:
            raise PermissionError(f"Revision mismatch for {repo}: got {revision}, expected {expected}")
        return f"https://huggingface.co/{repo}/resolve/{revision}/"

    def _remaining(self):
        return self.budget.limit_bytes - self.budget.used_bytes

    def _charge(self, repo, nbytes):
        if nbytes < 0 or nbytes > self._remaining():
            raise DownloadBudgetExceeded(f"Download budget cannot admit {nbytes} more bytes for {repo}")
        self.budget.used_bytes += nbytes
        self.budget.per_repo_bytes[repo] = self.budget.per_repo_bytes.get(repo, 0) + nbytes

    def _http_get(self, repo, url, headers, *, max_bytes, expected_status, expected_size=None, expected_range=None):
        """Read response bodies in <=1 MiB chunks and account for every consumed byte.
        No full shard fallback: status/range/encoding/length are checked before reading.
        Failed attempts retain their already-consumed bytes against the same budget.
        """
        if not (0 < max_bytes):
            raise ValueError(f"Invalid response bound for {url}")
        def admit():
            if self._remaining() <= 0 or (expected_size is not None and expected_size > self._remaining()):
                raise DownloadBudgetExceeded(f"Download budget exhausted before {url}; remaining={self._remaining()}")
        admit()
        if self._fetcher is not None:
            # Injected fixture transport returns a complete in-memory body; real HTTP
            # always uses the incremental reader below.
            self.budget.requests += 1
            status, hdrs, raw = self._fetcher(url, headers, self.timeout)
            self._charge(repo, len(raw))
            norm = {k.lower(): v for k, v in hdrs.items()}
            declared = _check_http_headers(status, norm, url, max_bytes=max_bytes,
                expected_status=expected_status, expected_size=expected_size, expected_range=expected_range)
            if len(raw) > max_bytes or (expected_size is not None and len(raw) != expected_size) or (declared is not None and len(raw) != declared):
                raise ValueError(f"Response exceeds or mismatches bounded length for {url}")
            return status, norm, raw

        last_err = None
        for attempt in range(self.max_retries):
            admit()
            self.budget.requests += 1
            try:
                with urlopen(Request(url, headers=headers), timeout=self.timeout) as resp:
                    norm = {k.lower(): v for k, v in resp.headers.items()}
                    declared = _check_http_headers(resp.status, norm, url, max_bytes=max_bytes,
                        expected_status=expected_status, expected_size=expected_size, expected_range=expected_range)
                    if declared is not None and declared > self._remaining():
                        raise DownloadBudgetExceeded(f"Response length exceeds remaining download budget for {url}")
                    body = io.BytesIO()
                    count = 0
                    # HTTPResponse enforces Content-Length framing. Without it,
                    # require EOF before accepting, including at the pinned limit.
                    while declared is None or count < declared:
                        bound = min(max_bytes - count, self._remaining())
                        if bound <= 0:
                            if declared is None and count == max_bytes and self._remaining() > 0:
                                probe = resp.read(1)
                                self._charge(repo, len(probe))
                                if probe:
                                    raise ValueError(f"Response exceeds bounded limit for {url}")
                                break
                            raise DownloadBudgetExceeded(f"Response incomplete at download bound for {url}")
                        n = min(_READ_CHUNK_BYTES, bound, declared - count if declared is not None else bound)
                        try:
                            chunk = resp.read(n)
                        except IncompleteRead as exc:
                            self._charge(repo, len(exc.partial))
                            raise OSError(f"Incomplete response for {url}") from exc
                        self._charge(repo, len(chunk))
                        if len(chunk) > n:
                            raise ValueError(f"Transport returned oversized chunk for {url}")
                        if not chunk:
                            break
                        body.write(chunk)
                        count += len(chunk)
                    if (declared is not None and count != declared) or (expected_size is not None and count != expected_size):
                        raise ValueError(f"Truncated or mismatched response for {url}: {count} bytes")
                    return resp.status, norm, body.getvalue()
            except HTTPError as exc:
                exc.close()
                if exc.code not in (429, 500, 502, 503, 504) or attempt + 1 >= self.max_retries:
                    raise
                last_err = exc
            except (URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt + 1 >= self.max_retries:
                    raise
            time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(f"Exhausted retries for {url}: {last_err}")

    def fetch_index(self, repo, revision):
        base = self._validate_pinned(repo, revision)
        ck = (repo, revision)
        if ck in self._index_cache:
            return self._index_cache[ck]
        pinned_size = _PINNED_INDEX_BYTES[repo]
        expected_size = pinned_size if self._fetcher is None else None
        max_bytes = pinned_size if self._fetcher is None else max(_MAX_INDEX_BYTES, pinned_size)
        url = base + "model.safetensors.index.json"
        cache_file = None
        if self.cache_dir:
            cache_file = self.cache_dir / f"{repo.replace('/', '__')}_{revision}_raw_v2.json"
        if cache_file is not None and cache_file.exists():
            if cache_file.is_symlink() or cache_file.stat().st_size > max_bytes or (expected_size is not None and cache_file.stat().st_size != expected_size):
                raise ValueError(f"Invalid cached pinned index for {repo}@{revision}")
            receipt = cache_file.with_suffix(".sha256")
            if receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size != 64:
                raise ValueError(f"Missing cached index integrity receipt for {repo}@{revision}")
            raw = cache_file.read_bytes()
            if sha256_bytes(raw) != receipt.read_text(encoding="ascii"):
                raise ValueError(f"Cached index SHA-256 mismatch for {repo}@{revision}")
            self.budget.cache_hits += 1
        else:
            _, _, raw = self._http_get(repo, url, {"Accept-Encoding": "identity"},
                max_bytes=max_bytes, expected_status=200, expected_size=expected_size)
        try:
            wm = json.loads(raw)["weight_map"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid index JSON in {url}") from exc
        if not isinstance(wm, dict) or (self._fetcher is None and not wm) or any(not isinstance(k, str) or not isinstance(v, str) or not _SHARD_RE.fullmatch(v) for k, v in wm.items()):
            raise ValueError(f"Invalid weight_map in {url}")
        if cache_file is not None and not cache_file.exists():
            _write_index_cache(cache_file, raw)
            _write_index_cache(cache_file.with_suffix(".sha256"), sha256_bytes(raw).encode("ascii"))
        self._index_cache[ck] = wm
        return wm

    def _fetch_range(self, repo, revision, shard, start, size):
        base = self._validate_pinned(repo, revision)
        if not _SHARD_RE.fullmatch(shard) or start < 0 or size <= 0:
            raise ValueError(f"Unsafe shard or range: {shard} {start} {size}")
        end = start + size - 1
        _, _, raw = self._http_get(repo, base + shard,
            {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            max_bytes=size, expected_status=206, expected_size=size, expected_range=(start,end))
        return raw

    def fetch_header(self, repo: str, revision: str, shard: str) -> tuple[int, dict[str, Any]]:
        ck = (repo, revision, shard)
        if ck in self._header_cache:
            return self._header_cache[ck]
        raw_len = self._fetch_range(repo, revision, shard, 0, 8)
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if not (0 < hdr_len <= _MAX_HEADER_BYTES):
            raise ValueError(f"Invalid remote header length {hdr_len} for {repo}/{shard}")
        raw_hdr = self._fetch_range(repo, revision, shard, 8, hdr_len)
        meta = json.loads(raw_hdr)
        val = (hdr_len + 8, meta)
        self._header_cache[ck] = val
        return val

    def extract_slice(
        self,
        repo: str,
        revision: str,
        source_key: str,
        *,
        row_start: int | None = None,
        row_count: int | None = None,
        col_start: int = 0,
        col_count: int | None = None,
    ) -> ExtractedSlice:
        """Extract a single tensor or contiguous row/column slice with exact format decoding."""
        before = self.budget.used_bytes
        wm = self.fetch_index(repo, revision)
        if source_key not in wm:
            raise KeyError(f"Source tensor key not found in {repo}: {source_key}")
        shard = wm[source_key]
        offset, meta = self.fetch_header(repo, revision, shard)
        entry = meta[source_key]
        full_shape = list(entry["shape"])
        dt = str(entry["dtype"])
        a, b = entry["data_offsets"]
        width = DTYPE_BYTES.get(dt)
        if width is None:
            raise ValueError(f"Unsupported remote dtype {dt} for {repo}/{source_key}")
        if b - a != math.prod(full_shape) * width:
            raise ValueError(f"Remote tensor byte size mismatch for {repo}/{source_key}")

        # Determine physical slice bounds
        if row_start is not None or row_count is not None:
            if len(full_shape) != 2 or row_start is None or row_count is None:
                raise ValueError(f"Row slicing requires 2D tensor and (row_start, row_count): {source_key}")
            if not (0 <= row_start < row_start + row_count <= full_shape[0]):
                raise ValueError(
                    f"Row slice [{row_start}:{row_start + row_count}] out of bounds for {full_shape}"
                )
            stride = full_shape[1] * width
            slice_a = a + row_start * stride
            slice_b = a + (row_start + row_count) * stride
            slice_shape = [row_count, full_shape[1]]
            eff_row_start = row_start
        else:
            slice_a, slice_b = a, b
            slice_shape = list(full_shape)
            eff_row_start = 0

        raw = self._fetch_range(repo, revision, shard, offset + slice_a, slice_b - slice_a)
        raw_hashes = [sha256_bytes(raw)]
        scale_key: str | None = None

        if dt in ("F8_E4M3", "F8_E4M3FN"):
            scale_key = _find_scale_key(wm, source_key)
            if scale_key is None:
                raise ValueError(f"Missing scale tensor for FP8 weight {repo}/{source_key}")
            s_shard = wm[scale_key]
            s_off, s_meta = self.fetch_header(repo, revision, s_shard)
            se = s_meta[scale_key]
            sa, sb = se["data_offsets"]
            s_raw = self._fetch_range(repo, revision, s_shard, s_off + sa, sb - sa)
            raw_hashes.append(sha256_bytes(s_raw))
            values = decode_fp8_block_scaled(
                raw,
                dt,
                full_shape,
                slice_shape,
                eff_row_start,
                s_raw,
                str(se["dtype"]),
                list(se["shape"]),
            )
            logical_shape = slice_shape
        elif dt == "U8" and source_key.endswith((".weight_packed", ".weight")) and len(full_shape) == 2:
            # MXFP4 packed weight (low-nibble-first E2M1 + E8M0 group-32 scale)
            scale_key = _find_scale_key(wm, source_key)
            if scale_key is None:
                raise ValueError(f"Missing MXFP4 scale tensor for {repo}/{source_key}")
            s_shard = wm[scale_key]
            s_off, s_meta = self.fetch_header(repo, revision, s_shard)
            se = s_meta[scale_key]
            s_full_shape = list(se["shape"])
            sa, sb = se["data_offsets"]
            if row_start is not None and row_count is not None:
                s_stride = s_full_shape[1] * DTYPE_BYTES[str(se["dtype"])]
                s_raw = self._fetch_range(
                    repo, revision, s_shard, s_off + sa + row_start * s_stride, row_count * s_stride
                )
                s_slice_shape = [row_count, s_full_shape[1]]
            else:
                s_raw = self._fetch_range(repo, revision, s_shard, s_off + sa, sb - sa)
                s_slice_shape = s_full_shape
            raw_hashes.append(sha256_bytes(s_raw))
            values, logical_shape = decode_mxfp4_group32(raw, slice_shape, s_raw, s_slice_shape)
        elif dt in ("BF16", "F16", "F32", "F64"):
            values = decode_tensor(raw, dt)
            logical_shape = slice_shape
        else:
            raise ValueError(f"Unsupported remote tensor encoding: {dt} ({source_key})")

        # Optional column slice after decoding (handles arbitrary target in_dim)
        if col_count is not None:
            if len(logical_shape) != 2:
                raise ValueError(f"Column slicing requires 2D tensor: {source_key}")
            rows, cols = logical_shape
            if not (0 <= col_start < col_start + col_count <= cols):
                raise ValueError(
                    f"Column slice [{col_start}:{col_start + col_count}] out of bounds for {logical_shape}"
                )
            sliced: list[float] = []
            for r in range(rows):
                off = r * cols + col_start
                sliced.extend(values[off : off + col_count])
            values = sliced
            logical_shape = [rows, col_count]

        return ExtractedSlice(
            repo=repo,
            revision=revision,
            source_key=source_key,
            row_start=row_start,
            row_count=row_count,
            col_start=col_start,
            col_count=col_count,
            source_dtype=dt,
            logical_shape=logical_shape,
            values=values,
            raw_sha256s=raw_hashes,
            scale_key=scale_key,
            bytes_downloaded=self.budget.used_bytes - before,
        )


def _find_scale_key(weight_map: dict[str, str], weight_key: str) -> str | None:
    base = weight_key
    for suffix in (".weight_packed", ".weight"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    candidates = (
        weight_key + "_scale_inv",
        weight_key + "_scale",
        base + ".weight_scale_inv",
        base + ".weight_scale",
        base + ".scale_inv",
        base + ".scale",
    )
    for c in candidates:
        if c in weight_map:
            return c
    return None
