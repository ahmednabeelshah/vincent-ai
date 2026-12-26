"""Selective HTTP Range extractor for pinned Hugging Face safetensors revisions.

Never downloads full shards. Caches index manifests and shard headers, enforces a
strict byte budget, validates HTTP 206 Content-Range responses, and supports
exponential backoff retries for transient network errors.
"""
from __future__ import annotations

import json
import math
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

    def _http_get(
        self,
        url: str,
        headers: dict[str, str],
        *,
        max_bytes: int,
    ) -> tuple[int, dict[str, str], bytes]:
        if max_bytes <= 0:
            raise ValueError(f"Invalid max_bytes bound: {max_bytes}")
        if self._fetcher is not None:
            status, hdrs, raw = self._fetcher(url, headers, self.timeout)
            norm = {k.lower(): v for k, v in hdrs.items()}
            enc = norm.get("content-encoding", "identity").lower().strip()
            if enc not in ("", "identity"):
                raise ValueError(f"Disallowed Content-Encoding '{enc}' for {url}")
            if len(raw) > max_bytes:
                raise ValueError(f"Response exceeds bounded limit ({len(raw)} > {max_bytes}) for {url}")
            return status, norm, raw
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                req = Request(url, headers=headers)
                with urlopen(req, timeout=self.timeout) as resp:
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    enc = hdrs.get("content-encoding", "identity").lower().strip()
                    if enc not in ("", "identity"):
                        raise ValueError(f"Disallowed Content-Encoding '{enc}' for {url}")
                    raw = resp.read(max_bytes + 1)
                    if len(raw) > max_bytes:
                        raise ValueError(f"Response exceeds bounded limit (>{max_bytes}) for {url}")
                    return resp.status, hdrs, raw
            except HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    last_err = exc
                    time.sleep(min(2.0 ** attempt, 8.0))
                    continue
                raise
            except (URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
                    continue
                raise
        raise RuntimeError(f"Exhausted retries for {url}: {last_err}")

    def fetch_index(self, repo: str, revision: str) -> dict[str, str]:
        base = self._validate_pinned(repo, revision)
        cache_key = (repo, revision)
        if cache_key in self._index_cache:
            return self._index_cache[cache_key]
        cache_file = None
        if self.cache_dir:
            safe = repo.replace("/", "__") + "_" + revision[:12] + "_index.json"
            cache_file = self.cache_dir / safe
            if cache_file.exists():
                wm = json.loads(cache_file.read_text(encoding="utf-8"))
                self._index_cache[cache_key] = wm
                self.budget.cache_hits += 1
                return wm
        status, _, raw = self._http_get(
            base + "model.safetensors.index.json",
            {"Accept-Encoding": "identity"},
            max_bytes=_MAX_INDEX_BYTES,
        )
        if status != 200:
            raise ValueError(f"Unexpected index status {status} for {repo}@{revision}")
        if len(raw) > _MAX_INDEX_BYTES:
            raise ValueError(f"Index exceeds limit for {repo}: {len(raw)}")
        wm = json.loads(raw)["weight_map"]
        self._index_cache[cache_key] = wm
        if cache_file:
            cache_file.write_text(json.dumps(wm, sort_keys=True), encoding="utf-8")
        return wm

    def _fetch_range(self, repo: str, revision: str, shard: str, start: int, size: int) -> bytes:
        base = self._validate_pinned(repo, revision)
        if not _SHARD_RE.fullmatch(shard):
            raise ValueError(f"Unsafe shard filename: {shard}")
        self.budget.reserve(repo, size)
        end = start + size - 1
        status, hdrs, raw = self._http_get(
            base + shard,
            {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            max_bytes=size,
        )
        if status != 206:
            raise ValueError(f"Strict HTTP 206 range rejected ({status}) for {repo}/{shard}")
        content_range = hdrs.get("content-range", "")
        if not re.fullmatch(rf"bytes {start}-{end}/\d+", content_range):
            raise ValueError(f"Unexpected Content-Range '{content_range}' for {repo}/{shard}")
        if len(raw) != size:
            raise ValueError(f"Range length mismatch: got {len(raw)}, expected {size}")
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
