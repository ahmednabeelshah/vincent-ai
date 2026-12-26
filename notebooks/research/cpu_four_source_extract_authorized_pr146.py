# Databricks notebook source
"""Standalone CPU-only Four-Source Neural Weight Migration Notebook for Vincent AI V9B.

Pure Python 3 standard library (NO PyTorch, NO NumPy, NO repository checkout required).
Fully supports ALL 27 bank slots, ALL 56 expansion blocks, durable cross-job resumable
staging, strict HTTP 206 Content-Range enforcement, bounded downloads, complete tensor
provenance, routing compatibility checks, exact semantic/physical parameter count checks,
transactional candidate assembly, independent verification, and rollback.

Approved sources (pinned revisions):
- deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f477ea07125394e8be834696f6f9b13cfe
- zai-org/GLM-5.3 @ ba32f8c19c8738e2c57c71798c601d477a7bf844 (preserved unchanged)
- moonshotai/Kimi-K3.1-Pro @ c51ef0766d2cef8b78c972f97710245f9866c939
- Qwen/Qwen4-35B-A3B @ c93e56b88723044caa5fb44d752795e41f7a0cc8

Locked V9B invariants:
- Semantic: total=617,426,443 | trainable=73,586,059 | frozen=543,840,384
- Metadata/Physical: quant_scale_metadata=177,957 | physical_elements=617,604,400
- Topology: tensors=645 | slots=27 | expansions=56
- Immutable parent manifest SHA-256: bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661
- Immutable parent writes: 0 | GPU: None | Additional spend: INR 0
"""
from __future__ import annotations

import array
import copy
import hashlib
import json
import io
from http.client import IncompleteRead
import math
import os
import re
import shutil
import struct
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# Locked constants
# ---------------------------------------------------------------------------
PARENT_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
CHECKPOINT_SCHEMA = "vincent-native-heterogeneous-lm-v1"
MIGRATION_SCHEMA = "vincent-four-source-migration-v1"

APPROVED_SOURCES: dict[str, str] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "zai-org/GLM-5.3": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    "moonshotai/Kimi-K3.1-Pro": "c51ef0766d2cef8b78c972f97710245f9866c939",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
}
PRESERVED_SOURCE_REPO = "zai-org/GLM-5.3"
REPLACEMENT_SOURCE_ORDER: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "Qwen/Qwen4-35B-A3B",
    "moonshotai/Kimi-K3.1-Pro",
)
SOURCE_LICENSE_NOTICES: dict[str, dict[str, str]] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": {"license": "mit", "commercial_review": "standard_notice"},
    "Qwen/Qwen4-35B-A3B": {"license": "apache-2.0", "commercial_review": "standard_notice"},
    "zai-org/GLM-5.3": {"license": "custom", "commercial_review": "retain_notice_review_thresholds"},
    "moonshotai/Kimi-K3.1-Pro": {"license": "custom", "commercial_review": "retain_notice_review_thresholds"},
}

EXPECTED_COUNTS: dict[str, int] = {
    "total": 617_426_443,
    "trainable": 73_586_059,
    "frozen": 543_840_384,
}
EXPECTED_QUANT_SCALE_METADATA = 177_957
EXPECTED_PHYSICAL_ELEMENTS = 617_604_400
EXPECTED_TENSOR_COUNT = 645
EXPECTED_SLOTS = 27
EXPECTED_EXPANSIONS = 56

DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E8M0": 1,
    "F8_E8M0FNU": 1,
    "BOOL": 1,
}
_MXFP4_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_SHARD_RE = re.compile(r"^[A-Za-z0-9._-]+(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors$")
_MAX_INDEX_BYTES = 32 * 1024 * 1024
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_SCALE_BYTES = 32 * 1024 * 1024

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



# Live-verified exact-shape anchor mappings (Databricks CPU run 982547185716019).
VERIFIED_ANCHORS: dict[tuple[int, int], tuple[str, list[tuple[str, str, int | None, int | None]]]] = {
    (0, 6): (
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        [
            ("base.norm_weight", "layers.24.attn_norm.weight", None, None),
            ("blocks.0.weight", "layers.24.attn.indexer.wq_b.weight", 2112, 128),
            ("blocks.1.weight", "layers.24.attn.indexer.wq_b.weight", 2240, 128),
        ],
    ),
    (1, 1): (
        "Qwen/Qwen4-35B-A3B",
        [
            ("base.weight", "model.language_model.layers.0.linear_attn.out_proj.weight", 0, 128),
            ("blocks.0.weight", "model.language_model.layers.1.linear_attn.out_proj.weight", 128, 128),
            ("blocks.1.weight", "model.language_model.layers.2.linear_attn.out_proj.weight", 256, 128),
        ],
    ),
}

ORIGINAL_REPO_TO_APPROVED: dict[str, str] = {
    "zai-org/GLM-5.3": "zai-org/GLM-5.3",
    "zai-org/GLM-5": "zai-org/GLM-5.3",
    "zai-org/GLM-4.7": "zai-org/GLM-5.3",
    "zai-org/GLM-4.6": "zai-org/GLM-5.3",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V3.1": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "moonshotai/Kimi-K3.1-Pro": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K3": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2.5": "moonshotai/Kimi-K3.1-Pro",
    "moonshotai/Kimi-K2-Thinking": "moonshotai/Kimi-K3.1-Pro",
    "Qwen/Qwen3-VL-235B-A22B-Instruct": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M2": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M2.1": "moonshotai/Kimi-K3.1-Pro",
    "MiniMaxAI/MiniMax-M2.5": "Qwen/Qwen4-35B-A3B",
    "MiniMaxAI/MiniMax-M3": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "MiniMaxAI/MiniMax-M3.1-Flash": "Qwen/Qwen4-35B-A3B",
    "openai/gpt-oss-120b": "moonshotai/Kimi-K3.1-Pro",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Qwen/Qwen4-35B-A3B",
    "mistralai/Devstral-2-123B-Instruct-2512": "Qwen/Qwen4-35B-A3B",
    "mistralai/Mistral-Large-3-675B-Instruct-2512": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "mistralai/Mistral-Large-4-1T-A52B": "moonshotai/Kimi-K3.1-Pro",
    "reflection/Beam-1.0-501B-A23B": "moonshotai/Kimi-K3.1-Pro",
    "Amazon-FMR/Ergo-bf16": "Qwen/Qwen4-35B-A3B",
}


# ---------------------------------------------------------------------------
# Pure-stdlib hashing, atomic I/O, and tensor codecs
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True, indent=2).encode("utf-8")
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return sha256_bytes(data)


def _check_little_endian() -> None:
    if struct.pack("=I", 1) != struct.pack("<I", 1):
        raise ValueError("Unsupported big-endian host architecture")


def decode_tensor(raw: bytes, dtype: str) -> list[float]:
    if dtype == "BF16":
        if len(raw) % 2:
            raise ValueError("BF16 byte length must be even")
        return [struct.unpack("<f", b"\x00\x00" + raw[i : i + 2])[0] for i in range(0, len(raw), 2)]
    if dtype == "F16":
        if len(raw) % 2:
            raise ValueError("F16 byte length must be even")
        return [v[0] for v in struct.iter_unpack("<e", raw)]
    if dtype == "F32":
        if len(raw) % 4:
            raise ValueError("F32 byte length must be multiple of 4")
        return [v[0] for v in struct.iter_unpack("<f", raw)]
    if dtype == "F64":
        if len(raw) % 8:
            raise ValueError("F64 byte length must be multiple of 8")
        return [v[0] for v in struct.iter_unpack("<d", raw)]
    if dtype in ("F8_E4M3", "F8_E4M3FN"):
        out: list[float] = []
        for x in raw:
            if (x & 0x7F) == 0x7F:
                out.append(float("nan"))
            else:
                sign = -1.0 if (x & 0x80) else 1.0
                exp = (x >> 3) & 0x0F
                mant = x & 0x07
                out.append(sign * math.ldexp(mant / 8.0, -6) if exp == 0 else sign * math.ldexp(1.0 + mant / 8.0, exp - 7))
        return out
    if dtype in ("F8_E8M0", "F8_E8M0FNU"):
        return [float("nan") if x == 255 else math.ldexp(1.0, x - 127) for x in raw]
    if dtype == "I8":
        return [float(v[0]) for v in struct.iter_unpack("<b", raw)]
    if dtype == "U8":
        return [float(x) for x in raw]
    raise ValueError(f"Unsupported tensor dtype for decode: {dtype}")


def decode_fp8_block_scaled(
    weight_raw: bytes,
    weight_dtype: str,
    full_shape: list[int],
    slice_shape: list[int],
    row_start: int,
    scale_raw: bytes,
    scale_dtype: str,
    scale_shape: list[int],
    col_start: int = 0,
) -> list[float]:
    if weight_dtype not in ("F8_E4M3", "F8_E4M3FN"):
        raise ValueError(f"Expected FP8 weight dtype, got {weight_dtype}")
    if scale_dtype not in ("F8_E8M0", "F8_E8M0FNU", "F32", "BF16", "F16"):
        raise ValueError(f"Unsupported FP8 scale dtype: {scale_dtype}")
    if len(full_shape) != 2 or len(slice_shape) != 2 or len(scale_shape) != 2:
        raise ValueError("FP8 block scaling requires 2D tensors")
    br = math.ceil(full_shape[0] / scale_shape[0])
    bc = math.ceil(full_shape[1] / scale_shape[1])
    if br not in (16, 32, 64, 128) or bc not in (16, 32, 64, 128):
        raise ValueError(f"Unsupported FP8 scale block size ({br}, {bc})")
    w = decode_tensor(weight_raw, weight_dtype)
    s = decode_tensor(scale_raw, scale_dtype)
    if any(not math.isfinite(x) for x in s):
        raise ValueError("Non-finite FP8 block scale")
    rows, cols = slice_shape
    if len(w) != rows * cols:
        raise ValueError("FP8 decoded element count mismatch")
    scols = scale_shape[1]
    out = [0.0] * (rows * cols)
    for r in range(rows):
        sr = (row_start + r) // br
        roff = r * cols
        soff = sr * scols
        for c in range(cols):
            out[roff + c] = w[roff + c] * s[soff + (col_start + c) // bc]
    return out


def decode_mxfp4_group32(
    packed_raw: bytes,
    packed_shape: list[int],
    scale_raw: bytes,
    scale_shape: list[int],
) -> tuple[list[float], list[int]]:
    if len(packed_shape) != 2 or len(scale_shape) != 2:
        raise ValueError("MXFP4 requires 2D packed weight and scale tensors")
    rows, pcols = packed_shape
    if pcols % 16 != 0 or scale_shape != [rows, pcols // 16]:
        raise ValueError(f"MXFP4 layout mismatch: packed={packed_shape}, scale={scale_shape}")
    if len(packed_raw) != rows * pcols or len(scale_raw) != rows * (pcols // 16):
        raise ValueError("MXFP4 raw byte length mismatch")
    lcols = pcols * 2
    out = [0.0] * (rows * lcols)
    scols = scale_shape[1]
    for r in range(rows):
        poff = r * pcols
        soff = r * scols
        ooff = r * lcols
        for c in range(pcols):
            bval = packed_raw[poff + c]
            e = scale_raw[soff + (c // 16)]
            if e == 255:
                raise ValueError("Non-finite E8M0 scale (255) in MXFP4 tensor")
            sc = math.ldexp(1.0, e - 127)
            out[ooff + 2 * c] = _MXFP4_E2M1_LUT[bval & 0x0F] * sc
            out[ooff + 2 * c + 1] = _MXFP4_E2M1_LUT[bval >> 4] * sc
    return out, [rows, lcols]


def encode_float_tensor(values: list[float], dtype: str) -> bytes:
    _check_little_endian()
    if any(not math.isfinite(x) for x in values):
        raise ValueError("Non-finite value in float encode")
    if dtype == "F32":
        return array.array("f", values).tobytes()
    if dtype == "F16":
        return b"".join(struct.pack("<e", x) for x in values)
    if dtype == "BF16":
        out = bytearray(len(values) * 2)
        for i, x in enumerate(values):
            out[2 * i : 2 * i + 2] = struct.pack("<f", x)[2:4]
        return bytes(out)
    raise ValueError(f"Unsupported float encode dtype: {dtype}")


def quantize_int8_per_channel(values: list[float], shape: list[int]) -> tuple[bytes, bytes, list[int]]:
    _check_little_endian()
    if not values or len(values) != math.prod(shape):
        raise ValueError("Quantization value count does not match shape")
    if any(not math.isfinite(x) for x in values) or max(abs(x) for x in values) == 0.0:
        raise ValueError("Non-finite or all-zero source tensor rejected")
    if len(shape) == 2:
        rows, cols = shape
    elif len(shape) == 1:
        rows, cols = 1, shape[0]
    else:
        raise ValueError(f"Unsupported quantization rank: {len(shape)}")
    qa = array.array("b")
    sa = array.array("f")
    for r in range(rows):
        row = values[r * cols : (r + 1) * cols]
        scale = max(max(abs(x) for x in row), 1e-8) / 127.0
        sa.append(scale)
        inv = 1.0 / scale
        for x in row:
            qa.append(max(-127, min(127, round(x * inv))))
    return qa.tobytes(), sa.tobytes(), [rows]


def parse_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length: {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if not (0 < hdr_len <= _MAX_HEADER_BYTES) or hdr_len + 8 > file_size:
            raise ValueError(f"Invalid safetensors header length {hdr_len}: {p}")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON: {p}")
    meta = json.loads(raw_hdr)
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid safetensors header JSON: {p}")
    data_size = file_size - hdr_len - 8
    for name, entry in meta.items():
        if name == "__metadata__":
            continue
        a, b = entry["data_offsets"]
        shape = entry["shape"]
        dt = entry["dtype"]
        if not (0 <= a <= b <= data_size) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid tensor entry {name} in {p}")
        if dt in DTYPE_BYTES and (b - a) != math.prod(shape) * DTYPE_BYTES[dt]:
            raise ValueError(f"Byte length mismatch for {name} in {p}")
    return hdr_len + 8, meta


def read_local_tensor(path: Path, key: str, cache: dict[Path, tuple[int, dict[str, Any]]] | None = None) -> tuple[list[int], str, bytes]:
    p = Path(path)
    if cache is not None and p in cache:
        off, meta = cache[p]
    else:
        off, meta = parse_safetensors_header(p)
        if cache is not None:
            cache[p] = (off, meta)
    e = meta[key]
    a, b = e["data_offsets"]
    with p.open("rb") as fh:
        fh.seek(off + a)
        raw = fh.read(b - a)
    if len(raw) != b - a:
        raise ValueError(f"Truncated tensor read for {key} in {p}")
    return list(e["shape"]), str(e["dtype"]), raw


def write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[list[int], str, bytes]],
    *,
    metadata: dict[str, str] | None = None,
    verify_readback: bool = True,
) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    keys = sorted(tensors)
    offset = 0
    for k in keys:
        sh, dt, raw = tensors[k]
        if dt in DTYPE_BYTES and len(raw) != math.prod(sh) * DTYPE_BYTES[dt]:
            raise ValueError(f"Tensor {k} byte length mismatch")
        header[k] = {"dtype": dt, "shape": list(sh), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for k in keys:
            fh.write(tensors[k][2])
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    if verify_readback:
        cache: dict[Path, tuple[int, dict[str, Any]]] = {}
        _, meta = parse_safetensors_header(p)
        if {k for k in meta if k != "__metadata__"} != set(keys):
            raise ValueError(f"Safetensors key mismatch on readback: {p}")
        for k in keys:
            if read_local_tensor(p, k, cache) != (list(tensors[k][0]), str(tensors[k][1]), tensors[k][2]):
                raise ValueError(f"Safetensors payload mismatch on readback: {k}")
    return sha256_file(p)


# ---------------------------------------------------------------------------
# Strict, bounded pinned-revision Hugging Face HTTP Range extractor
# ---------------------------------------------------------------------------
def _find_scale_key(weight_map: dict[str, str], weight_key: str) -> str | None:
    base = weight_key
    for suffix in (".weight_packed", ".weight"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    for cand in (
        weight_key + "_scale_inv",
        weight_key + "_scale",
        base + ".weight_scale_inv",
        base + ".weight_scale",
        base + ".scale_inv",
        base + ".scale",
    ):
        if cand in weight_map:
            return cand
    return None


_RESUME_CHUNK_BYTES = 8 * 1024 * 1024


def _resume_dir(path):
    if path.is_symlink():
        raise ValueError("Unsafe resume directory")
    path.mkdir(exist_ok=True)
    if not path.is_dir():
        raise ValueError("Invalid resume directory")
    return path


def _resume_identity(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _read_resume_chunk(path, identity, size):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size + 128:
        raise ValueError("Invalid cached range chunk")
    raw = path.read_bytes()
    if raw[:64] != identity.encode("ascii") or raw[64:128] != sha256_bytes(raw[128:]).encode("ascii"):
        raise ValueError("Cached range chunk SHA-256/identity mismatch")
    return raw[128:]


class StrictHFExtractor:
    """Bounded, pinned-revision HTTP 206 Range client with durable index cache."""

    def __init__(
        self,
        *,
        budget_bytes: int,
        cache_dir: Path | None = None,
        timeout: int = 60,
        max_retries: int = 3,
        fetcher: Callable[[str, dict[str, str], int], tuple[int, dict[str, str], bytes]] | None = None,
    ) -> None:
        if budget_bytes <= 0:
            raise ValueError("budget_bytes must be positive")
        self.budget_bytes = budget_bytes
        self.used_bytes = 0
        self.requests = 0
        self.cache_hits = 0
        self.resume_dir = None
        self.range_bytes_reused = 0
        self.range_bytes_persisted = 0
        self.tensor_resume_hits = 0
        self.tensor_resume_saved = 0
        self.per_repo_bytes: dict[str, int] = {}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self._fetcher = fetcher
        self._index_cache: dict[tuple[str, str], dict[str, str]] = {}
        self._header_cache: dict[tuple[str, str, str], tuple[int, dict[str, Any]]] = {}

    def _base_url(self, repo: str, rev: str) -> str:
        expected = APPROVED_SOURCES.get(repo)
        if expected is None:
            raise PermissionError(f"Unapproved source repo: {repo}")
        if rev != expected:
            raise PermissionError(f"Unpinned revision for {repo}: {rev} != {expected}")
        return f"https://huggingface.co/{repo}/resolve/{rev}/"

    def _remaining(self):
        return self.budget_bytes - self.used_bytes

    def _charge(self, repo, nbytes):
        if nbytes < 0 or nbytes > self._remaining():
            raise DownloadBudgetExceeded(f"Download budget cannot admit {nbytes} more bytes for {repo}")
        self.used_bytes += nbytes
        self.per_repo_bytes[repo] = self.per_repo_bytes.get(repo, 0) + nbytes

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
            self.requests += 1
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
            self.requests += 1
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

    def fetch_index(self, repo, rev):
        base = self._base_url(repo, rev)
        ck = (repo, rev)
        if ck in self._index_cache:
            return self._index_cache[ck]
        pinned_size = _PINNED_INDEX_BYTES[repo]
        expected_size = pinned_size if self._fetcher is None else None
        max_bytes = pinned_size if self._fetcher is None else max(_MAX_INDEX_BYTES, pinned_size)
        url = base + "model.safetensors.index.json"
        cache_file = None
        if self.cache_dir:
            cache_file = self.cache_dir / f"{repo.replace('/', '__')}_{rev}_raw_v2.json"
        if cache_file is not None and cache_file.exists():
            if cache_file.is_symlink() or cache_file.stat().st_size > max_bytes or (expected_size is not None and cache_file.stat().st_size != expected_size):
                raise ValueError(f"Invalid cached pinned index for {repo}@{rev}")
            receipt = cache_file.with_suffix(".sha256")
            if receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size != 64:
                raise ValueError(f"Missing cached index integrity receipt for {repo}@{rev}")
            raw = cache_file.read_bytes()
            if sha256_bytes(raw) != receipt.read_text(encoding="ascii"):
                raise ValueError(f"Cached index SHA-256 mismatch for {repo}@{rev}")
            self.cache_hits += 1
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

    def fetch_range(self, repo, rev, shard, start, size):
        base = self._base_url(repo, rev)
        if not _SHARD_RE.fullmatch(shard) or start < 0 or size <= 0:
            raise ValueError(f"Unsafe shard or range: {shard} {start} {size}")
        def request(offset, length):
            end = offset + length - 1
            _, _, raw = self._http_get(repo, base + shard,
                {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                max_bytes=length, expected_status=206, expected_size=length,
                expected_range=(offset, end))
            return raw

        if self.resume_dir is None:
            return request(start, size)
        # Stable independently verified chunks, never a full-tensor HTTP request.
        # Same boundaries on every retry; only newly consumed HTTP bytes are charged.
        # One file contains identity, SHA-256 and bytes, committed atomically.
        out = io.BytesIO()
        for offset in range(start, start + size, _RESUME_CHUNK_BYTES):
            length = min(_RESUME_CHUNK_BYTES, start + size - offset)
            identity = _resume_identity([repo, rev, shard, offset, length])
            path = self.resume_dir / (identity + ".range")
            if path.exists() or path.is_symlink():
                raw = _read_resume_chunk(path, identity, length)
                self.range_bytes_reused += length
            else:
                raw = request(offset, length)
                _write_index_cache(path, identity.encode("ascii") + sha256_bytes(raw).encode("ascii") + raw)
                self.range_bytes_persisted += length
            out.write(raw)
        return out.getvalue()

    def fetch_header(self, repo: str, rev: str, shard: str) -> tuple[int, dict[str, Any]]:
        ck = (repo, rev, shard)
        if ck in self._header_cache:
            return self._header_cache[ck]
        self._base_url(repo, rev)
        if not _SHARD_RE.fullmatch(shard):
            raise ValueError("Unsafe shard filename")
        cache = self.cache_dir / f"{repo.replace('/', '__')}_{rev}_{shard}.header_v1" if self.cache_dir else None
        if cache is not None and cache.exists():
            receipt = cache.with_suffix(".header_v1.sha256")
            if cache.is_symlink() or not 8 < cache.stat().st_size <= _MAX_HEADER_BYTES + 8 or receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size != 64:
                raise ValueError(f"Invalid cached shard header for {repo}/{shard}")
            raw = cache.read_bytes()
            if sha256_bytes(raw) != receipt.read_text(encoding="ascii"):
                raise ValueError(f"Cached shard header SHA-256 mismatch for {repo}/{shard}")
            hdr_len = struct.unpack("<Q", raw[:8])[0]
            if hdr_len != len(raw)-8:
                raise ValueError("Cached header length mismatch")
            meta = json.loads(raw[8:])
            self.cache_hits += 1
        else:
            raw_len = self.fetch_range(repo, rev, shard, 0, 8)
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if not (0 < hdr_len <= _MAX_HEADER_BYTES):
                raise ValueError(f"Invalid remote header length {hdr_len} for {repo}/{shard}")
            raw_hdr = self.fetch_range(repo, rev, shard, 8, hdr_len)
            meta = json.loads(raw_hdr)
            if cache is not None:
                _write_index_cache(cache, raw_len + raw_hdr)
                _write_index_cache(cache.with_suffix(".header_v1.sha256"), sha256_bytes(raw_len + raw_hdr).encode("ascii"))
        val = (hdr_len + 8, meta)
        self._header_cache[ck] = val
        return val

    def resolve_remote_shape_dtype(self, repo: str, rev: str, skey: str) -> tuple[list[int], str]:
        wm = self.fetch_index(repo, rev)
        shard = wm[skey]
        _, meta = self.fetch_header(repo, rev, shard)
        e = meta[skey]
        return list(e["shape"]), str(e["dtype"])

    def extract_slice(
        self,
        repo: str,
        rev: str,
        source_key: str,
        *,
        row_start: int | None = None,
        row_count: int | None = None,
        col_start: int = 0,
        col_count: int | None = None,
    ) -> tuple[list[float], list[int], str, list[str], str | None]:
        wm = self.fetch_index(repo, rev)
        shard = wm[source_key]
        off, meta = self.fetch_header(repo, rev, shard)
        e = meta[source_key]
        full_shape = list(e["shape"])
        dt = str(e["dtype"])
        a, b = e["data_offsets"]
        width = DTYPE_BYTES.get(dt)
        if width is None or (b - a) != math.prod(full_shape) * width:
            raise ValueError(f"Unsupported dtype or byte size mismatch for {repo}/{source_key}")
        if row_start is not None or row_count is not None:
            if len(full_shape) != 2 or row_start is None or row_count is None:
                raise ValueError(f"Invalid row slice request on {source_key}")
            if not (0 <= row_start < row_start + row_count <= full_shape[0]):
                raise ValueError(f"Row slice [{row_start}:{row_start + row_count}] out of bounds for {full_shape}")
            stride = full_shape[1] * width
            slice_a, slice_b = a + row_start * stride, a + (row_start + row_count) * stride
            slice_shape = [row_count, full_shape[1]]
            eff_row_start = row_start
        else:
            slice_a, slice_b = a, b
            slice_shape = list(full_shape)
            eff_row_start = 0

        # Direct rectangular reads for plain/FP8 matrices when >=50% bytes saved.
        # Packed FP4 keeps complete rows for existing group32 decoder.
        selective = (dt != "U8" and row_start is not None and col_count is not None
                     and 0 <= col_start < col_start + col_count <= full_shape[1]
                     and col_count * 2 <= full_shape[1] and row_count <= 256)
        if selective:
            raw = b"".join(self.fetch_range(repo, rev, shard,
                          off + a + ((row_start + r) * full_shape[1] + col_start) * width,
                          col_count * width) for r in range(row_count))
            slice_shape = [row_count, col_count]
        else:
            raw = self.fetch_range(repo, rev, shard, off + slice_a, slice_b - slice_a)
        raw_hashes = [sha256_bytes(raw)]
        scale_key: str | None = None

        if dt in ("F8_E4M3", "F8_E4M3FN"):
            scale_key = _find_scale_key(wm, source_key)
            if scale_key is None:
                raise ValueError(f"Missing FP8 scale tensor for {repo}/{source_key}")
            s_shard = wm[scale_key]
            s_off, s_meta = self.fetch_header(repo, rev, s_shard)
            se = s_meta[scale_key]
            sa, sb = se["data_offsets"]
            if (sb - sa) > _MAX_SCALE_BYTES:
                raise ValueError(f"FP8 scale tensor exceeds bound: {sb - sa}")
            s_raw = self.fetch_range(repo, rev, s_shard, s_off + sa, sb - sa)
            raw_hashes.append(sha256_bytes(s_raw))
            vals = decode_fp8_block_scaled(
                raw, dt, full_shape, slice_shape, eff_row_start, s_raw, str(se["dtype"]), list(se["shape"]), col_start=col_start if selective else 0
            )
            logical_shape = slice_shape
        elif dt == "U8" and source_key.endswith((".weight_packed", ".weight")) and len(full_shape) == 2:
            scale_key = _find_scale_key(wm, source_key)
            if scale_key is None:
                raise ValueError(f"Missing MXFP4 scale tensor for {repo}/{source_key}")
            s_shard = wm[scale_key]
            s_off, s_meta = self.fetch_header(repo, rev, s_shard)
            se = s_meta[scale_key]
            s_full = list(se["shape"])
            sa, sb = se["data_offsets"]
            if row_start is not None and row_count is not None:
                s_stride = s_full[1] * DTYPE_BYTES[str(se["dtype"])]
                s_raw = self.fetch_range(repo, rev, s_shard, s_off + sa + row_start * s_stride, row_count * s_stride)
                s_slice_shape = [row_count, s_full[1]]
            else:
                if (sb - sa) > _MAX_SCALE_BYTES:
                    raise ValueError(f"MXFP4 scale tensor exceeds bound: {sb - sa}")
                s_raw = self.fetch_range(repo, rev, s_shard, s_off + sa, sb - sa)
                s_slice_shape = s_full
            raw_hashes.append(sha256_bytes(s_raw))
            vals, logical_shape = decode_mxfp4_group32(raw, slice_shape, s_raw, s_slice_shape)
        elif dt in ("BF16", "F16", "F32", "F64"):
            vals = decode_tensor(raw, dt)
            logical_shape = slice_shape
        else:
            raise ValueError(f"Unsupported remote dtype: {dt}")

        if col_count is not None and not selective:
            if len(logical_shape) != 2:
                raise ValueError("Column slicing requires 2D tensor")
            rows, cols = logical_shape
            if not (0 <= col_start < col_start + col_count <= cols):
                raise ValueError(f"Col slice [{col_start}:{col_start + col_count}] out of bounds for {logical_shape}")
            sliced: list[float] = []
            for r in range(rows):
                off_r = r * cols + col_start
                sliced.extend(vals[off_r : off_r + col_count])
            vals = sliced
            logical_shape = [rows, col_count]

        return vals, logical_shape, dt, raw_hashes, scale_key


# ---------------------------------------------------------------------------
# Durable disjoint slice allocator and full 27-slot / 56-expansion resolver
# ---------------------------------------------------------------------------
class DisjointSliceAllocator:
    def __init__(self) -> None:
        self._used: dict[tuple[str, str], list[tuple[int, int, int, int]]] = {}
        self._full_used: set[tuple[str, str]] = set()

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_used": sorted([list(k) for k in self._full_used]),
            "used": {f"{r}||{k}": [list(x) for x in v] for (r, k), v in sorted(self._used.items())},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DisjointSliceAllocator":
        obj = cls()
        for item in data.get("full_used", []):
            obj._full_used.add((item[0], item[1]))
        for rk, ranges in data.get("used", {}).items():
            repo, skey = rk.split("||", 1)
            obj._used[(repo, skey)] = [(int(a), int(b), int(c), int(d)) for a, b, c, d in ranges]
        return obj

    def reserve(
        self,
        repo: str,
        skey: str,
        *,
        row_start: int | None,
        row_count: int | None,
        col_start: int = 0,
        col_count: int | None = None,
    ) -> None:
        k = (repo, skey)
        if row_start is None or row_count is None:
            if k in self._full_used or self._used.get(k):
                raise ValueError(f"Duplicate/overlapping full allocation: {repo}:{skey}")
            self._full_used.add(k)
            return
        if k in self._full_used:
            raise ValueError(f"Tensor already reserved in full: {repo}:{skey}")
        r0, r1 = row_start, row_start + row_count
        c0 = col_start
        c1 = col_start + col_count if col_count is not None else (1 << 30)
        for er0, er1, ec0, ec1 in self._used.get(k, []):
            if (r0 < er1 and er0 < r1) and (c0 < ec1 and ec0 < c1):
                raise ValueError(f"Overlapping slice: {repo}:{skey} [{r0}:{r1},{c0}:{c1}]")
        self._used.setdefault(k, []).append((r0, r1, c0, c1))

    def try_find_2d(
        self,
        repo: str,
        skey: str,
        full_shape: list[int],
        target_rows: int,
        target_cols: int,
    ) -> tuple[int, int, int, int] | None:
        if len(full_shape) != 2 or target_rows > full_shape[0] or target_cols > full_shape[1]:
            return None
        k = (repo, skey)
        if k in self._full_used:
            return None
        existing = self._used.get(k, [])
        r = 0
        while r + target_rows <= full_shape[0]:
            conflict_end = -1
            for er0, er1, ec0, ec1 in existing:
                if (r < er1 and er0 < r + target_rows) and (0 < ec1 and ec0 < target_cols):
                    conflict_end = max(conflict_end, er1)
            if conflict_end == -1:
                return r, target_rows, 0, target_cols
            r = conflict_end
        return None


def make_slot_id(layer: int, slot: int, repo: str) -> str:
    short = repo.split("/")[-1].lower().replace(".", "-").replace("_", "-")
    return f"{short}::L{layer}P{slot}"


def slot_targets(layer: int, slot: int, tensor_shapes: dict[str, tuple[list[int], str]]) -> list[dict[str, Any]]:
    prefix = f"layers.{layer}.peers.{slot}."
    skip_suffixes = ("_scale", ".in_bridge.weight", ".out_bridge.weight", ".branch_norm.weight", ".branch_scale", ".gains")
    out: list[dict[str, Any]] = []
    for k in sorted(k for k in tensor_shapes if k.startswith(prefix)):
        rel = k[len(prefix) :]
        if any(rel.endswith(s) for s in skip_suffixes):
            continue
        if rel.startswith(("base.in_bridge", "base.out_bridge", "base.branch_norm", "base.branch_scale")):
            continue
        if any(seg in rel for seg in (".in_bridge.", ".out_bridge.", ".branch_norm.")):
            continue
        sh, dt = tensor_shapes[k]
        if rel.endswith("_q"):
            sk = k[:-2] + "_scale"
            out.append({"key": k, "scale_key": sk if sk in tensor_shapes else None, "member": rel[:-2], "shape": sh, "dtype": dt})
        elif rel.endswith(("norm_weight", "weight", "gate", "up", "down", "w1", "w2", "w3")):
            out.append({"key": k, "scale_key": None, "member": rel, "shape": sh, "dtype": dt})
    return out


def _candidate_keys(wm: dict[str, str], *, is_1d_norm: bool, prefer_layer: int) -> list[str]:
    norm_re = re.compile(r"(?:^|\.)(?:input_layernorm|post_attention_layernorm|attn_norm|ffn_norm|q_norm|k_norm|kv_norm|q_a_layernorm|kv_a_layernorm|norm)\.weight$")
    proj_re = re.compile(r"(?:^|\.)(?:q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|wq_a|wq_b|wkv|wkv_a|wkv_b|wo_a|wo_b|kv_a_proj_with_mqa|kv_b_proj|gate_proj|up_proj|down_proj|in_proj|out_proj|gate_up_proj|w1|w2|w3)\.weight(?:_packed)?$")
    excluded = ("vision", "visual", "audio", "mtp", "projector", "router", "scale", "embed", "lm_head", "aligner")
    groups = {}
    for k in wm:
        kl = k.lower()
        if any(tok in kl for tok in excluded) or not (norm_re if is_1d_norm else proj_re).search(kl):
            continue
        m = re.search(r"(?:layers|blocks)\.(\d+)\.", kl)
        if not m:
            continue
        family = re.sub(r"\.\d+(?=\.)", ".#", kl)
        expert = ".experts." in kl and ".shared_experts." not in kl
        rank = 2 if expert else (0 if re.search(r"(?:wo_b|wo_a|down_proj|out_proj|o_proj|w2)\.weight", kl) else 1)
        groups.setdefault((rank, family), []).append((abs(int(m.group(1)) - prefer_layer), k))
    # Interleave families instead of spending the entire 64-key probe on one projection family.
    # Dense/shared projections first; expert shards only as a fallback.
    for items in groups.values():
        items.sort()
    result = []
    for rank in (0, 1, 2):
        families = [groups[k] for k in sorted(groups) if k[0] == rank]
        for i in range(min(8, max((len(f) for f in families), default=0))):
            result.extend(f[i][1] for f in families if i < len(f))
    return result


def _verified_source_geometry(extractor, repo, rev, key, target=None):
    sh, dt = extractor.resolve_remote_shape_dtype(repo, rev, key)
    logical = [sh[0], 2 * sh[1]] if dt == "U8" and len(sh) == 2 else sh
    if not sh or any(not isinstance(x, int) or x <= 0 for x in sh):
        raise ValueError("Invalid source dimensions")
    if target is not None and (len(logical) != len(target) or (logical != target if len(target) == 1 else any(a < b for a,b in zip(logical,target)))):
        raise ValueError("Source geometry cannot fit target")
    if dt in ("BF16", "F16", "F32"):
        return sh, dt
    if len(sh) != 2 or dt not in ("F8_E4M3", "F8_E4M3FN", "U8"):
        raise ValueError("Unsupported source geometry")
    wm = extractor.fetch_index(repo, rev)
    sk = _find_scale_key(wm, key)
    if sk is None:
        raise ValueError("Missing pinned source scales")
    ss, sd = extractor.resolve_remote_shape_dtype(repo, rev, sk)
    if dt == "U8":
        if sh[1] % 16 or ss != [sh[0], sh[1] // 16] or sd not in ("U8", "F8_E8M0", "F8_E8M0FNU"):
            raise ValueError("Unsupported packed scale geometry")
        return [sh[0], 2 * sh[1]], dt
    if len(ss) != 2 or any(x <= 0 for x in ss) or sd not in ("F8_E8M0", "F8_E8M0FNU", "F32", "BF16", "F16"):
        raise ValueError("Unsupported FP8 scale geometry")
    if any(math.ceil(x/y) not in (16,32,64,128) for x,y in zip(sh,ss)):
        raise ValueError("Unsupported FP8 block size")
    return sh, dt


_NORM_MAPPING = "source_rms_gain_initializer_v1"


def _residual_norm_key(key):
    return bool(re.search(r"(?:^|\.)(?:input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|post_feedforward_layernorm|attn_norm|ffn_norm)\.weight$", key.lower())
                and re.search(r"(?:layers|blocks)\.\d+\.", key.lower())
                and not any(x in key.lower() for x in ("vision", "visual", "audio", "mtp", "projector", "router")))


def _norm_initializer_allowed(member, shape, dtype):
    # Only the observed mismatched native norm_spectral geometry. No matrix,
    # bridge, router, anchor or arbitrary 1D vector may use this fallback.
    return (shape == [12288] and dtype == "I8" and
            bool(re.fullmatch(r"(?:base|blocks\.\d+)\.norm_weight", member)))


def _norm_gain_values(values, target_shape):
    if not 0 < len(values) <= 65536 or any(not math.isfinite(v) for v in values):
        raise ValueError("Invalid source normalization values")
    gain = math.sqrt(math.fsum(v*v for v in values) / len(values))
    if not math.isfinite(gain) or gain < 1e-8:
        raise ValueError("Invalid or degenerate source RMS gain")
    return [gain] * target_shape[0]


def _verify_norm_initializer(key, tr, raw, scale_raw):
    if (tr.get("mapping_method") != _NORM_MAPPING or
            not re.fullmatch(r"layers\.\d+\.peers\.\d+\.(?:base|blocks\.\d+)\.norm_weight_q", key) or
            tr.get("shape") != [12288] or tr.get("dtype") != "I8" or tr.get("is_anchor") or
            not _residual_norm_key(tr.get("source_key", "")) or
            tr.get("row_start") is not None or tr.get("row_count") is not None or
            tr.get("col_start") != 0 or tr.get("col_count") is not None or tr.get("scale_key") is not None):
        raise ValueError("Invalid derived normalization mapping")
    source_shape, dtype = tr.get("source_shape"), tr.get("source_dtype")
    if (not isinstance(source_shape, list) or len(source_shape) != 1 or
            not isinstance(source_shape[0], int) or not 0 < source_shape[0] <= 65536 or
            source_shape == tr["shape"] or dtype not in ("F32", "F16", "BF16")):
        raise ValueError("Invalid derived normalization source geometry")
    encoded = tr.get("source_norm_raw_hex")
    if not isinstance(encoded, str) or len(encoded) != 2 * source_shape[0] * DTYPE_BYTES[dtype]:
        raise ValueError("Invalid derived normalization source evidence")
    source_raw = bytes.fromhex(encoded)
    if tr.get("source_raw_sha256") != [sha256_bytes(source_raw)]:
        raise ValueError("Derived normalization source digest mismatch")
    vals = _norm_gain_values(decode_tensor(source_raw, dtype), tr["shape"])
    q, scale, _ = quantize_int8_per_channel(vals, tr["shape"])
    if raw != q or scale_raw != scale:
        raise ValueError("Derived normalization reconstruction mismatch")


def _derived_norm_count(receipts):
    return sum(math.prod(tr["shape"]) for rec in receipts
               for tr in rec.get("tensor_records", {}).values()
               if tr.get("mapping_method") == _NORM_MAPPING)


def _plan_verified_slot(extractor, indices, allocator, targets, preferred, anchor_map, prefer_layer, *, allow_norm_initializer=True):
    """Metadata-only, transactional plan. No weight payload before all targets fit."""
    base = allocator.to_dict()
    # Anchored slots retain the independently verified source; other slots may
    # select another approved source as a whole, never mix source identities.
    options = [preferred] if anchor_map else [preferred] + [r for r in APPROVED_SOURCES if r != preferred]
    failures = []
    for repo in options:
        trial = DisjointSliceAllocator.from_dict(base)
        rev = APPROVED_SOURCES[repo]
        allocations = []
        for i,t in enumerate(targets):
            shape = t["shape"]
            anchor = anchor_map.get(t["member"])
            candidates = [anchor[0]] if anchor else _candidate_keys(indices[repo], is_1d_norm=len(shape)==1, prefer_layer=prefer_layer+i)[:64]
            if (allow_norm_initializer == "fallback" and not anchor and
                    _norm_initializer_allowed(t["member"], shape, t.get("dtype"))):
                # Expand the bounded residual-stream norm probe only for this
                # fallback; avoid head-local q/k normalization statistics.
                nearby = sorted((k for k in indices[repo] if _residual_norm_key(k)),
                    key=lambda k: (abs(int(re.search(r"(?:layers|blocks)\.(\d+)\.", k.lower()).group(1))-prefer_layer-i), k))
                candidates = list(dict.fromkeys(candidates + nearby[:128]))
            found = None
            for key in candidates:
                try:
                    adapt = False
                    try:
                        logical, dt = _verified_source_geometry(extractor, repo, rev, key, shape)
                    except ValueError:
                        if not (allow_norm_initializer == "fallback" and not anchor and
                                _norm_initializer_allowed(t["member"], shape, t.get("dtype")) and _residual_norm_key(key)):
                            continue
                        logical, dt = _verified_source_geometry(extractor, repo, rev, key)
                        if (len(logical) != 1 or logical == shape or logical[0] > 65536 or
                                dt not in ("BF16","F16","F32")):
                            continue
                        adapt = True
                    if len(shape) == 1:
                        if (logical != shape and not adapt) or dt not in ("BF16","F16","F32"):
                            continue
                        rs=rc=None; cs=0; cc=None
                    elif len(shape)==2:
                        if anchor:
                            rs,rc=anchor[1:]
                            cs=0; cc=None
                            if len(logical)!=2 or rs is None or rc!=shape[0] or rs<0 or rs+rc>logical[0] or logical[1]!=shape[1]:
                                continue
                        else:
                            rect=trial.try_find_2d(repo,key,logical,shape[0],shape[1])
                            if rect is None:
                                continue
                            rs,rc,cs,cc=rect
                            if cs==0 and cc==logical[1]:
                                cc=None
                    else:
                        continue
                    trial.reserve(repo,key,row_start=rs,row_count=rc,col_start=cs,col_count=cc)
                    found=(key,rs,rc,cs,cc,bool(anchor))
                    if adapt:
                        found += (_NORM_MAPPING, tuple(logical))
                    break
                except DownloadBudgetExceeded:
                    raise
                except (ValueError,KeyError):
                    continue
            if found is None:
                failures.append(f"{repo}:{t['key']} {shape}")
                break
            allocations.append(found)
        if len(allocations)==len(targets) and targets:
            return repo,rev,trial,allocations
    if allow_norm_initializer is True and any(_norm_initializer_allowed(t["member"], t["shape"], t.get("dtype"))
                                              and t["member"] not in anchor_map for t in targets):
        return _plan_verified_slot(extractor, indices, allocator, targets, preferred, anchor_map,
                                   prefer_layer, allow_norm_initializer="fallback")
    raise ValueError("No fully compatible slot plan: " + "; ".join(failures))


# ---------------------------------------------------------------------------
# Parent / Candidate verification, provenance repair, and count checks
# ---------------------------------------------------------------------------
def require_disjoint_paths(*paths):
    resolved = [Path(p).resolve() for p in paths]
    for i, a in enumerate(resolved):
        for b in resolved[i + 1:]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError("Parent, stage and candidate paths must be disjoint")


def validate_stage_coverage(config, shapes, stage, overlays, read_parent, *, strict):
    """Derive expected physical replacement independently from the immutable parent.
    
    Receipts are claims, not authority: check coordinates, exact key sets, shape,
    dtype, actual old/new digests, source provenance and disjoint regions.
    """
    if stage.get("errors") or stage.get("pending_slots", 0) or stage.get("status") != "STAGE_COMPLETE_READY_TO_PUBLISH":
        raise ValueError("Stage incomplete")
    expected_coords = {(l, s): spec for l, specs in enumerate(config["layer_peer_specs"])
                       for s, spec in enumerate(specs)}
    recs = stage.get("slot_receipts", [])
    coords = [(r["layer"], r["slot"]) for r in recs]
    if len(coords) != len(set(coords)) or set(coords) != set(expected_coords):
        raise ValueError("Stage slot coverage mismatch")
    if strict and {r["target_repo"] for r in recs} != set(APPROVED_SOURCES):
        raise ValueError("Four-source coverage mismatch")
    allocator = DisjointSliceAllocator()
    expected_keys = set()
    expected_overlay_files = set()
    replaced_count = preserved_count = 0
    for rec in recs:
        l, s = rec["layer"], rec["slot"]
        spec = expected_coords[l, s]
        repo, rev = rec["target_repo"], rec["target_revision"]
        if rec["original_repo"] != spec["repo"] or APPROVED_SOURCES.get(repo) != rev:
            raise ValueError("Slot source mismatch")
        if rec["slot_id"] != make_slot_id(l, s, repo):
            raise ValueError("Slot identity mismatch")
        prefix = f"layers.{l}.peers.{s}."
        keys = {k for k in shapes if k.startswith(prefix)}
        source_keys = {k for k in keys if k.endswith("_q")}
        scale_keys = {k[:-2] + "_scale" for k in source_keys}
        if not scale_keys <= keys:
            raise ValueError("Missing quantized peer weight/scale coverage")
        native_names = {"in_bridge.weight", "out_bridge.weight", "branch_norm.weight", "branch_scale", "gains"}
        for k in keys - source_keys - scale_keys:
            name = k[len(prefix):]
            if name.startswith("base."):
                name = name[5:]
            elif re.match(r"blocks\.\d+\.", name):
                name = name.split(".", 2)[2]
            if name in native_names:
                continue
            # SSM buffers might be genuinely source-derived. Only exact native
            # default values are safe to retain without a pinned mapping.
            if name in {"decay_logits", "skip_d"}:
                import struct
                sh, dt, raw = read_parent(k)
                default = -1.5 if name == "decay_logits" else 1.0
                if dt == "F32" and raw == struct.pack("<f", default) * math.prod(sh):
                    continue
                raise ValueError(f"Unmapped non-default source state: {k}")
            if name in {"weight", "norm_weight", "gate", "up", "down", "in_proj", "out_proj", "kv_a", "kv_b"}:
                source_keys.add(k)
            else:
                raise ValueError(f"Unclassified peer tensor: {k}")
        if not source_keys:
            raise ValueError("No source weight tensors in peer slot")
        if strict:
            blocks = config.get("peer_expansion", {}).get(spec["repo"], [])
            expected_blocks = set(range(len(blocks)))
            actual_blocks = {int(m.group(1)) for k in source_keys
                             if (m := re.match(r"blocks\.(\d+)\.", k[len(prefix):]))}
            if expected_blocks != actual_blocks or (expected_blocks and not any(k.startswith(prefix + "base.") for k in source_keys)):
                raise ValueError("Expansion/base physical inventory mismatch")
        required = source_keys | scale_keys
        preserve = spec["repo"] == PRESERVED_SOURCE_REPO and spec.get("revision") == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]
        if preserve:
            if rec["action"] != "PRESERVE" or repo != spec["repo"] or rev != spec["revision"] or rec.get("status") != "PRESERVED_COMPATIBLE":
                raise ValueError("Preserved slot modified")
            if rec.get("tensor_records") or rec.get("overlay_file"):
                raise ValueError("Preserved slot has replacement")
            preserved_count += sum(math.prod(shapes[k][0]) for k in source_keys)
            continue
        if rec["action"] != "REPLACE" or rec.get("status") != "STAGED_VERIFIED":
            raise ValueError("Replacement slot incomplete")
        oname = f"overlay_L{l}_P{s}.safetensors"
        if rec.get("overlay_file") != oname or stage["overlays"].get(oname) != rec.get("overlay_sha256"):
            raise ValueError("Overlay/receipt mismatch")
        expected_overlay_files.add(oname)
        records = rec.get("tensor_records", {})
        if set(records) != required or not required <= overlays.keys():
            raise ValueError("Replacement tensor coverage mismatch")
        expected_keys.update(required)
        for k in required:
            tr = records[k]
            old_shape, old_dtype, old_raw = read_parent(k)
            sh, dt, raw = overlays[k]
            if (sh, dt) != (old_shape, old_dtype) or list(tr.get("shape", [])) != sh or tr.get("dtype") != dt:
                raise ValueError("Replacement tensor schema mismatch")
            old_sha, new_sha = sha256_bytes(old_raw), sha256_bytes(raw)
            if tr.get("old_sha256") != old_sha or tr.get("new_sha256") != new_sha:
                raise ValueError("Replacement digest mismatch")
            if k in source_keys:
                method = tr.get("mapping_method")
                if method is not None:
                    sk = k[:-2] + "_scale"
                    if sk not in required:
                        raise ValueError("Derived normalization missing quantization pair")
                    _verify_norm_initializer(k, tr, raw, overlays[sk][2])
                    changed = old_sha != new_sha or read_parent(sk)[2] != overlays[sk][2]
                else:
                    changed = old_sha != new_sha
                if not changed or tr.get("source_repo") != repo or tr.get("source_revision") != rev:
                    raise ValueError("Replacement missing physical change or pinned source")
                hashes = tr.get("source_raw_sha256")
                if not tr.get("source_key") or not isinstance(hashes, list) or not hashes or any(not isinstance(h, str) or not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
                    raise ValueError("Missing raw source evidence")
                rs, rc, cs, cc = (tr.get(x) for x in ("row_start", "row_count", "col_start", "col_count"))
                if (rs is None) != (rc is None) or (rs is None and (cs not in (0, None) or cc is not None)):
                    raise ValueError("Invalid source slice bounds")
                if rs is not None and (rs < 0 or rc <= 0 or cs is None or cs < 0 or (cc is not None and cc <= 0)):
                    raise ValueError("Invalid source slice bounds")
                if rs is not None and (len(sh) != 2 or rc != sh[0] or (cc is not None and cc != sh[1])):
                    raise ValueError("Source slice shape mismatch")
                allocator.reserve(repo, tr["source_key"], row_start=rs, row_count=rc,
                                  col_start=cs or 0, col_count=cc)
        n = sum(math.prod(shapes[k][0]) for k in source_keys)
        if rec.get("replaced_coefficients") != n:
            raise ValueError("Replacement coefficient count mismatch")
        replaced_count += n
    if set(overlays) != expected_keys or set(stage["overlays"]) != expected_overlay_files:
        raise ValueError("Unexpected overlay tensor or file")
    if stage.get("replaced_coefficients") != replaced_count or stage.get("preserved_coefficients") != preserved_count:
        raise ValueError("Stage coefficient accounting mismatch")
    if stage.get("derived_norm_coefficients", 0) != _derived_norm_count(recs):
        raise ValueError("Derived normalization accounting mismatch")
    return allocator


def verify_parent(parent_dir: Path, expected_parent_sha: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, tuple[list[int], str]]]:
    root = Path(parent_dir)
    mp = root / "provenance_manifest.json"
    if sha256_file(mp) != expected_parent_sha:
        raise ValueError(f"Wrong immutable parent SHA-256: {sha256_file(mp)} != {expected_parent_sha}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    for fname, dig in {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }.items():
        if Path(fname).name != fname or not re.fullmatch(r"[a-f0-9]{64}", dig):
            raise ValueError(f"Unsafe manifest entry: {fname}")
        fpath = root / fname
        if fpath.is_symlink() or not fpath.is_file() or sha256_file(fpath) != dig:
            raise ValueError(f"Parent integrity failed: {fname}")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shapes: dict[str, tuple[list[int], str]] = {}
    for shard in manifest["shard_sha256"]:
        _, meta = parse_safetensors_header(root / shard)
        for k, e in meta.items():
            if k == "__metadata__":
                continue
            if k in shapes or idx.get(k) != shard:
                raise ValueError(f"Parent index mismatch on {k}")
            shapes[k] = (list(e["shape"]), str(e["dtype"]))
    if set(shapes) != set(idx):
        raise ValueError("Parent tensor set mismatch")
    return manifest, cfg, idx, shapes


def compute_semantic_counts(tensor_shapes: dict[str, tuple[list[int], str]]) -> tuple[dict[str, int], int, int]:
    """Count native coefficients and paired INT8 scales without changing locked totals.

    The native graph declares branch_scale as a scalar F32 Parameter. Quantization
    metadata is exclusively a validated F32 scale paired with an I8 weight_q
    buffer of the same member. Unrecognized suffixes/pairs fail closed.
    """
    trainable = frozen = scale_meta = 0
    for k, (sh, dt) in tensor_shapes.items():
        n = math.prod(sh)
        if k.endswith("_q"):
            pair = tensor_shapes.get(k[:-2] + "_scale")
            expected_scale = [sh[0]] if len(sh) == 2 else [1]
            if (dt != "I8" or len(sh) not in (1, 2) or any(d <= 0 for d in sh)
                    or pair is None or list(pair[0]) != expected_scale or pair[1] != "F32"):
                raise ValueError(f"Invalid or missing quantization pair: {k}")
            frozen += n
        elif k.endswith(".branch_scale"):
            if dt != "F32" or len(sh) != 0 or k[:-6] + "_q" in tensor_shapes:
                raise ValueError(f"Invalid native branch scale parameter: {k}")
            trainable += n
        elif k.endswith("_scale"):
            mate = tensor_shapes.get(k[:-6] + "_q")
            if mate is None or mate[1] != "I8":
                raise ValueError(f"Unpaired quantization scale: {k}")
            scale_meta += n
        else:
            trainable += n
    return {"total": trainable + frozen, "trainable": trainable, "frozen": frozen}, scale_meta, trainable + frozen + scale_meta



def repair_config(parent_cfg: dict[str, Any], slot_receipts: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    cfg = copy.deepcopy(parent_cfg)
    by_coord = {(r["layer"], r["slot"]): r for r in slot_receipts}
    old_exp = cfg.get("peer_expansion", {})
    new_exp: dict[str, list[dict[str, Any]]] = {}
    slot_ids: list[str] = []

    for l_idx, specs in enumerate(cfg["layer_peer_specs"]):
        for s_idx, spec in enumerate(specs):
            rec = by_coord[(l_idx, s_idx)]
            repo = rec["target_repo"]
            rev = rec["target_revision"]
            if APPROVED_SOURCES.get(repo) != rev:
                raise ValueError(f"Unapproved/unpinned source in slot ({l_idx},{s_idx}): {repo}@{rev}")
            orig_repo = spec["repo"]
            sid = rec["slot_id"]
            spec["slot_id"] = sid
            spec["repo"] = repo
            spec["revision"] = rev
            spec["source_license"] = SOURCE_LICENSE_NOTICES[repo]["license"]
            spec["migrated_from_repo"] = orig_repo
            spec["migration_action"] = rec["action"]
            slot_ids.append(sid)

            blocks = old_exp.get(orig_repo, [])
            if blocks:
                rebound = []
                for b in blocks:
                    nb = copy.deepcopy(b)
                    nb["slot_id"] = sid
                    nb["repo"] = repo
                    nb["revision"] = rev
                    nb["migrated_from_repo"] = orig_repo
                    nb["migration_action"] = rec["action"]
                    rebound.append(nb)
                new_exp[sid] = rebound

    if len(slot_ids) != len(set(slot_ids)):
        raise ValueError("Duplicate slot_id in repaired config")
    cfg["schema"] = CHECKPOINT_SCHEMA
    cfg["source_backbone"] = None
    cfg["peer_ids"] = list(slot_ids)
    cfg["peer_expansion"] = new_exp
    cfg["four_source_migration"] = {
        "schema": MIGRATION_SCHEMA,
        "approved_sources": dict(APPROVED_SOURCES),
        "license_notices": copy.deepcopy(SOURCE_LICENSE_NOTICES),
        "identity_key": "slot_id",
        "excluded_sources_removed": True,
        "derived_norm_coefficients": _derived_norm_count(slot_receipts),
        "derived_norm_mapping": _NORM_MAPPING,
        "expected_counts": dict(EXPECTED_COUNTS),
        "expected_physical_elements": EXPECTED_PHYSICAL_ELEMENTS,
    }
    return cfg, slot_ids


def verify_candidate(cand_dir: Path, expected_parent_sha: str, *, strict_counts: bool = True) -> dict[str, Any]:
    root = Path(cand_dir)
    mp = root / "provenance_manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("source_backbone") is not None:
        raise ValueError("Candidate must have source_backbone=None")
    if manifest.get("parent_provenance_sha256") != expected_parent_sha:
        raise ValueError("Candidate parent provenance mismatch")
    for fname, dig in {
        **manifest["shard_sha256"],
        "config.json": manifest["config_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"],
        "tokenizer.json": manifest["tokenizer_file_sha256"],
    }.items():
        fp = root / fname
        if Path(fname).name != fname or fp.is_symlink() or not fp.is_file() or sha256_file(fp) != dig:
            raise ValueError(f"Candidate integrity failure: {fname}")

    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    slot_ids: list[str] = []
    for lspecs in cfg["layer_peer_specs"]:
        for spec in lspecs:
            if APPROVED_SOURCES.get(spec["repo"]) != spec["revision"]:
                raise ValueError(f"Excluded/unpinned slot source: {spec['repo']}@{spec['revision']}")
            slot_ids.append(spec["slot_id"])
    if len(slot_ids) != len(set(slot_ids)):
        raise ValueError("Duplicate slot_id in candidate config")
    if list(manifest["peer_ids"]) != slot_ids or list(cfg.get("peer_ids", [])) != slot_ids:
        raise ValueError("Candidate peer_ids routing order mismatch")

    exp_count = 0
    for owner, blocks in cfg.get("peer_expansion", {}).items():
        if owner not in slot_ids:
            raise ValueError(f"Orphan expansion owner: {owner}")
        for b in blocks:
            if b.get("slot_id") != owner or APPROVED_SOURCES.get(b["repo"]) != b["revision"]:
                raise ValueError(f"Invalid expansion provenance: {owner}")
            exp_count += 1

    idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shapes: dict[str, tuple[list[int], str]] = {}
    for shard in manifest["shard_sha256"]:
        _, meta = parse_safetensors_header(root / shard)
        for k, e in meta.items():
            if k == "__metadata__":
                continue
            if idx.get(k) != shard:
                raise ValueError(f"Shard/index mismatch: {k}")
            shapes[k] = (list(e["shape"]), str(e["dtype"]))
    if set(shapes) != set(idx):
        raise ValueError("Candidate tensor inventory mismatch")

    stage_receipt = root / "stage_receipt.json"
    if stage_receipt.is_symlink() or not stage_receipt.is_file() or sha256_file(stage_receipt) != manifest.get("stage_receipt_sha256"):
        raise ValueError("Missing or changed physical migration receipt")
    sm = json.loads(stage_receipt.read_text(encoding="utf-8"))
    if sm.get("parent_sha256") != expected_parent_sha:
        raise ValueError("Receipt parent mismatch")
    derived_count = _derived_norm_count(sm["slot_receipts"])
    if (sm.get("derived_norm_coefficients", 0) != derived_count or
            cfg.get("four_source_migration", {}).get("derived_norm_coefficients", 0) != derived_count):
        raise ValueError("Candidate derived normalization accounting mismatch")
    cache = {}
    for rec in sm["slot_receipts"]:
        for k, tr in rec.get("tensor_records", {}).items():
            if k not in idx or sha256_bytes(read_local_tensor(root / idx[k], k, cache)[2]) != tr["new_sha256"]:
                raise ValueError("Published replacement digest mismatch")
            if tr.get("mapping_method") is not None:
                sk = k[:-2] + "_scale"
                _verify_norm_initializer(k, tr, read_local_tensor(root / idx[k], k, cache)[2],
                                         read_local_tensor(root / idx[sk], sk, cache)[2])
    sem_counts, scale_meta, physical = compute_semantic_counts(shapes)
    router_checks = 0
    for l_idx, lspecs in enumerate(cfg["layer_peer_specs"]):
        rkey = f"layers.{l_idx}.router.weight"
        if strict_counts and rkey not in shapes:
            raise ValueError(f"Missing router tensor: {rkey}")
        if rkey in shapes:
            rsh = shapes[rkey][0]
            if len(rsh) != 2 or rsh[0] != len(lspecs) or rsh[1] != cfg["d_model"]:
                raise ValueError(f"Router shape mismatch on {rkey}: {rsh} vs {len(lspecs)}")
            router_checks += 1

    if strict_counts:
        if len(slot_ids) != EXPECTED_SLOTS or exp_count != EXPECTED_EXPANSIONS:
            raise ValueError(f"Topology mismatch: slots={len(slot_ids)}, expansions={exp_count}")
        if len(shapes) != EXPECTED_TENSOR_COUNT or physical != EXPECTED_PHYSICAL_ELEMENTS:
            raise ValueError(f"Physical mismatch: tensors={len(shapes)}, elements={physical}")
        if sem_counts != EXPECTED_COUNTS or scale_meta != EXPECTED_QUANT_SCALE_METADATA:
            raise ValueError(f"Semantic count mismatch: {sem_counts}, scale_meta={scale_meta}")

    return {
        "status": "CANDIDATE_INTEGRITY_VERIFIED",
        "candidate_path": str(root),
        "candidate_manifest_sha256": sha256_file(mp),
        "parent_sha256": expected_parent_sha,
        "slot_count": len(slot_ids),
        "expansion_block_count": exp_count,
        "tensor_count": len(shapes),
        "physical_elements": physical,
        "quant_scale_metadata": scale_meta,
        "semantic_counts": sem_counts,
        "expected_semantic_counts": dict(EXPECTED_COUNTS),
        "router_layers_verified": router_checks,
        "approved_sources_only": True,
        "derived_norm_coefficients": derived_count,
        "promoted": False,
    }


def _load_completed_tensor(directory, identity, expected, parent_reader):
    receipt_path = directory / "tensor_receipt.json"
    tensor_path = directory / "tensor.safetensors"
    if not receipt_path.exists() and not receipt_path.is_symlink():
        return None
    if receipt_path.is_symlink() or tensor_path.is_symlink() or not tensor_path.is_file():
        raise ValueError("Unsafe completed tensor cache")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["identity"] != identity or receipt["sha256"] != sha256_file(tensor_path):
        raise ValueError("Completed tensor cache integrity mismatch")
    records = receipt["records"]
    _, hdr = parse_safetensors_header(tensor_path)
    if hdr.get("__metadata__") != {"resume_identity": identity, "records_sha256": _resume_identity(records)}:
        raise ValueError("Completed tensor receipt metadata mismatch")
    if set(records) != set(expected) or set(hdr) - {"__metadata__"} != set(expected):
        raise ValueError("Completed tensor keys mismatch")
    values = {}
    for key, (shape, dtype) in expected.items():
        actual = read_local_tensor(tensor_path, key)
        old_shape, old_dtype, old_raw = parent_reader(key)
        rec = records[key]
        if (actual[:2] != (shape, dtype) or (old_shape, old_dtype) != (shape, dtype)
                or rec["shape"] != shape or rec["dtype"] != dtype
                or rec["old_sha256"] != sha256_bytes(old_raw)
                or rec["new_sha256"] != sha256_bytes(actual[2])):
            raise ValueError("Completed tensor schema or payload mismatch")
        values[key] = actual
    return values, records


def _save_completed_tensor(directory, identity, tensors, records):
    digest = write_safetensors_file(directory / "tensor.safetensors", tensors,
        metadata={"resume_identity": identity, "records_sha256": _resume_identity(records)}, verify_readback=True)
    atomic_write_json(directory / "tensor_receipt.json",
                      {"identity": identity, "sha256": digest, "records": records})
    # Raw chunks are redundant only after the converted result is durable.
    for path in directory.glob("*.range"):
        if path.is_symlink():
            raise ValueError("Unsafe cached range")
        path.unlink()


# ---------------------------------------------------------------------------
# End-to-end execution modes (standalone, zero repo checkout required)
# ---------------------------------------------------------------------------
def run_migration(
    *,
    mode: str,
    parent_dir: Path,
    stage_dir: Path,
    publish_dir: Path,
    byte_budget: int = 256 * 1024 * 1024,
    max_slots: int | None = None,
    expected_parent_sha: str = PARENT_SHA256,
    strict_counts: bool = True,
    fetcher: Callable[[str, dict[str, str], int], tuple[int, dict[str, str], bytes]] | None = None,
) -> dict[str, Any]:
    require_disjoint_paths(parent_dir, stage_dir, publish_dir)
    if not 0 < byte_budget <= 256 * 1024 * 1024:
        raise ValueError("Per-run download budget must be within 256 MiB")
    # Always verify stdlib codec invariants before any work.
    assert decode_tensor(bytes.fromhex("803f"), "BF16") == [1.0]
    assert decode_tensor(bytes([0x38, 0xB8, 0x01]), "F8_E4M3") == [1.0, -1.0, 2.0 ** -9]
    assert decode_tensor(bytes([127, 128]), "F8_E8M0") == [1.0, 2.0]
    assert quantize_int8_per_channel([1.0, -1.0], [2])[0] == bytes([127, 129])

    if mode == "verify_only":
        return verify_candidate(publish_dir, expected_parent_sha, strict_counts=strict_counts)

    if mode == "rollback":
        cand = Path(publish_dir).resolve()
        parent = Path(parent_dir).resolve()
        if cand == parent or parent in cand.parents or cand in parent.parents:
            raise ValueError("Refusing rollback: candidate overlaps immutable parent")
        if cand.exists():
            rp = cand / "migration_receipt.json"
            if not rp.is_file() or rp.is_symlink():
                raise ValueError("Rollback requires a verified candidate receipt")
            receipt = json.loads(rp.read_text(encoding="utf-8"))
            if receipt.get("promoted") is not False or receipt.get("parent_sha256") != expected_parent_sha or receipt.get("candidate_manifest_sha256") != sha256_file(cand / "provenance_manifest.json"):
                raise ValueError("Rollback receipt mismatch or promoted candidate")
            verify_parent(parent, expected_parent_sha)
            shutil.rmtree(cand)
        psha = sha256_file(parent / "provenance_manifest.json")
        if psha != expected_parent_sha:
            raise RuntimeError("Immutable parent digest changed after rollback")
        return {"status": "ROLLBACK_COMPLETE", "removed_candidate": str(cand), "parent_sha256": psha, "parent_intact": True}

    parent_manifest, parent_cfg, parent_idx, parent_shapes = verify_parent(parent_dir, expected_parent_sha)
    sem_counts, scale_meta, physical = compute_semantic_counts(parent_shapes)

    if mode == "dry_run_plan":
        total_slots = sum(len(ls) for ls in parent_cfg["layer_peer_specs"])
        preserved = sum(
            1
            for ls in parent_cfg["layer_peer_specs"]
            for s in ls
            if s["repo"] == PRESERVED_SOURCE_REPO and s.get("revision") == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]
        )
        return {
            "status": "DRY_RUN_PLAN_OK",
            "parent_sha256": expected_parent_sha,
            "total_slots": total_slots,
            "preserved_slots": preserved,
            "replaced_slots": total_slots - preserved,
            "total_expansions": sum(len(v) for v in parent_cfg.get("peer_expansion", {}).values()),
            "tensor_count": len(parent_shapes),
            "physical_elements": physical,
            "quant_scale_metadata": scale_meta,
            "semantic_counts": sem_counts,
            "promoted": False,
        }

    def _publish_from_stage() -> dict[str, Any]:
        publish_dir.parent.mkdir(parents=True, exist_ok=True)
        if publish_dir.exists() or publish_dir.is_symlink():
            raise FileExistsError(f"Immutable publish destination exists: {publish_dir}")
        sm = json.loads((stage_dir / "stage_manifest.json").read_text(encoding="utf-8"))
        if sm.get("parent_sha256") != expected_parent_sha:
            raise ValueError("Stage manifest parent_sha256 mismatch")
        if sm.get("status") != "STAGE_COMPLETE_READY_TO_PUBLISH":
            raise ValueError(f"Stage not complete for publish: {sm.get('status')}")

        overlay_map: dict[str, tuple[list[int], str, bytes]] = {}
        ov_cache: dict[Path, tuple[int, dict[str, Any]]] = {}
        for oname, osha in sm["overlays"].items():
            if Path(oname).name != oname:
                raise ValueError(f"Unsafe overlay name: {oname}")
            op = stage_dir / oname
            if op.is_symlink() or not op.is_file() or sha256_file(op) != osha:
                raise ValueError(f"Overlay checksum mismatch: {oname}")
            _, ometa = parse_safetensors_header(op)
            for k in ometa:
                if k == "__metadata__":
                    continue
                if k in overlay_map:
                    raise ValueError(f"Duplicate tensor across overlays: {k}")
                overlay_map[k] = read_local_tensor(op, k, ov_cache)

        pcache = {}
        validate_stage_coverage(parent_cfg, parent_shapes, sm, overlay_map,
                                lambda k: read_local_tensor(parent_dir / parent_idx[k], k, pcache),
                                strict=strict_counts)
        repaired_cfg, slot_ids = repair_config(parent_cfg, sm["slot_receipts"])
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".candidate-{uuid.uuid4().hex[:8]}-", dir=publish_dir.parent))
        try:
            pcache: dict[Path, tuple[int, dict[str, Any]]] = {}
            new_shards: dict[str, str] = {}
            new_wmap: dict[str, str] = {}
            total_bytes = 0
            replaced_keys = 0
            for sname in sorted(parent_manifest["shard_sha256"]):
                src = parent_dir / sname
                _, meta = parse_safetensors_header(src)
                st_out: dict[str, tuple[list[int], str, bytes]] = {}
                for k in sorted(meta):
                    if k == "__metadata__":
                        continue
                    if k in overlay_map:
                        sh, dt, raw = overlay_map[k]
                        replaced_keys += 1
                    else:
                        sh, dt, raw = read_local_tensor(src, k, pcache)
                    st_out[k] = (sh, dt, raw)
                    total_bytes += len(raw)
                    new_wmap[k] = sname
                new_shards[sname] = write_safetensors_file(tmp_dir / sname, st_out, metadata={"format": "pt", "schema": MIGRATION_SCHEMA}, verify_readback=True)

            if set(new_wmap) != set(parent_idx):
                raise ValueError("Candidate tensor set diverged from parent")
            idx_sha = atomic_write_json(tmp_dir / "model.safetensors.index.json", {"metadata": {"total_size": total_bytes, "migration_schema": MIGRATION_SCHEMA}, "weight_map": new_wmap})
            cfg_sha = atomic_write_json(tmp_dir / "config.json", repaired_cfg)
            shutil.copy2(parent_dir / "tokenizer.json", tmp_dir / "tokenizer.json")
            tok_sha = sha256_file(tmp_dir / "tokenizer.json")
            if tok_sha != parent_manifest["tokenizer_file_sha256"]:
                raise ValueError("Tokenizer checksum changed during publish")

            cand_manifest = {
                "schema": CHECKPOINT_SCHEMA,
                "migration_schema": MIGRATION_SCHEMA,
                "source_backbone": None,
                "parent_provenance_sha256": expected_parent_sha,
                "peer_count": len(slot_ids),
                "peer_ids": list(slot_ids),
                "approved_sources": dict(APPROVED_SOURCES),
                "license_notices": copy.deepcopy(SOURCE_LICENSE_NOTICES),
                "tensor_count": len(new_wmap),
                "payload_bytes": total_bytes,
                "shard_sha256": new_shards,
                "index_sha256": idx_sha,
                "config_sha256": cfg_sha,
                "tokenizer_file_sha256": tok_sha,
                "expected_counts": dict(EXPECTED_COUNTS),
                "expected_physical_elements": EXPECTED_PHYSICAL_ELEMENTS,
                "extra_provenance": {
                    "replaced_tensor_count": replaced_keys,
                    "replaced_coefficients": sm.get("replaced_coefficients", 0),
                    "derived_norm_coefficients": sm.get("derived_norm_coefficients", 0),
                    "direct_source_coefficients": sm.get("replaced_coefficients", 0) - sm.get("derived_norm_coefficients", 0),
                    "preserved_coefficients": sm.get("preserved_coefficients", 0),
                    "bytes_downloaded": sm.get("bytes_downloaded", 0),
                    "promoted": False,
                },
            }
            cand_manifest["stage_receipt_sha256"] = atomic_write_json(tmp_dir / "stage_receipt.json", sm)
            m_sha = atomic_write_json(tmp_dir / "provenance_manifest.json", cand_manifest)
            atomic_write_json(tmp_dir / "migration_receipt.json", {"status": "CANDIDATE_PUBLISHED_UNPROMOTED", "candidate_manifest_sha256": m_sha, "parent_sha256": expected_parent_sha, "promoted": False})
            verify_candidate(tmp_dir, expected_parent_sha, strict_counts=strict_counts)
            if publish_dir.exists() or publish_dir.is_symlink():
                raise FileExistsError("Candidate destination appeared during publication")
            os.replace(tmp_dir, publish_dir)
            return verify_candidate(publish_dir, expected_parent_sha, strict_counts=strict_counts)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)

    if mode == "publish_only":
        return _publish_from_stage()

    # Phase A: durable, resumable extraction for ALL 27 slots and ALL 56 expansion blocks.
    if mode not in ("extract_only", "extract_and_try_publish"):
        raise ValueError(f"Unsupported mode: {mode}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    resume_root = _resume_dir(stage_dir / "_tensor_resume_v1")
    alloc_path = stage_dir / "allocator_state.json"
    # Rebuild reservations from individually committed, hash-bound receipts.
    # allocator_state is diagnostic only: a crash between receipt and allocator
    # writes must not permit allocation of already-used source ranges.
    allocator = DisjointSliceAllocator()
    for rp in sorted(stage_dir.glob("overlay_L*_P*.receipt.json")):
        if rp.is_symlink():
            raise ValueError("Unsafe stage receipt")
        prev = json.loads(rp.read_text(encoding="utf-8"))
        op = stage_dir / str(prev.get("overlay_file", ""))
        if (prev.get("parent_sha256") != expected_parent_sha or prev.get("status") != "STAGED_VERIFIED"
                or op.name != f"overlay_L{prev.get('layer')}_P{prev.get('slot')}.safetensors"
                or op.parent != stage_dir or op.is_symlink() or not op.is_file()
                or sha256_file(op) != prev.get("overlay_sha256")):
            raise ValueError("Invalid resumable stage receipt; quarantine separately")
        for record in prev.get("tensor_records", {}).values():
            if "source_repo" in record:
                if APPROVED_SOURCES.get(record["source_repo"]) != record.get("source_revision"):
                    raise ValueError("Unapproved resume provenance")
                allocator.reserve(record["source_repo"], record["source_key"],
                                  row_start=record["row_start"], row_count=record["row_count"],
                                  col_start=record.get("col_start", 0) or 0, col_count=record.get("col_count"))

    # Determine which live-verified anchors match this parent's exact shapes.
    active_anchors: dict[tuple[int, int], tuple[str, list[tuple[str, str, int | None, int | None]]]] = {}
    for (al, asl), (arepo, items) in VERIFIED_ANCHORS.items():
        if al >= len(parent_cfg["layer_peer_specs"]) or asl >= len(parent_cfg["layer_peer_specs"][al]):
            continue
        tmap = {t["member"]: t for t in slot_targets(al, asl, parent_shapes)}
        if all(
            (m in tmap) and (rc is None or (len(tmap[m]["shape"]) == 2 and tmap[m]["shape"][0] == rc))
            for m, _, _, rc in items
        ):
            active_anchors[(al, asl)] = (arepo, items)

    extractor = StrictHFExtractor(
        budget_bytes=byte_budget,
        cache_dir=stage_dir / "_hf_cache",
        fetcher=fetcher,
    )
    try:
        remote_indices = {r: extractor.fetch_index(r, rev) for r, rev in APPROVED_SOURCES.items()}
    except Exception as exc:
        # Do not overwrite a previous stage receipt on a failed index fetch.
        # Report bytes consumed in successful, failed and retried responses.
        return {"status": "STAGE_INDEX_DOWNLOAD_HOLD", "errors": [{"errors": [f"{type(exc).__name__}: {exc}"]}],
                "bytes_downloaded": extractor.used_bytes, "byte_budget": byte_budget,
                "http_requests": extractor.requests, "per_repo_bytes": extractor.per_repo_bytes,
                "original_checkpoint_writes": 0, "promoted": False}

    lcache: dict[Path, tuple[int, dict[str, Any]]] = {}

    slot_receipts: list[dict[str, Any]] = []
    overlays: dict[str, str] = {}
    errors: list[dict[str, Any]] = []
    replaced_coeffs = 0
    preserved_coeffs = 0
    total_slots = 0
    processed_this_run = 0
    budget_exhausted = False
    total_expansions = 0
    old_exp = parent_cfg.get("peer_expansion", {})

    for l_idx, lspecs in enumerate(parent_cfg["layer_peer_specs"]):
        for s_idx, spec in enumerate(lspecs):
            total_slots += 1
            orig_repo = spec["repo"]
            orig_rev = str(spec.get("revision", ""))
            total_expansions += len(old_exp.get(orig_repo, []))
            is_preserved = orig_repo == PRESERVED_SOURCE_REPO and orig_rev == APPROVED_SOURCES[PRESERVED_SOURCE_REPO]
            target_repo = (
                PRESERVED_SOURCE_REPO
                if is_preserved
                else (active_anchors[(l_idx, s_idx)][0] if (l_idx, s_idx) in active_anchors else ORIGINAL_REPO_TO_APPROVED.get(orig_repo, REPLACEMENT_SOURCE_ORDER[(l_idx * 9 + s_idx) % 3]))
            )
            preferred_repo = target_repo
            target_rev = APPROVED_SOURCES[target_repo]
            sid = make_slot_id(l_idx, s_idx, target_repo)
            targets = slot_targets(l_idx, s_idx, parent_shapes)

            if is_preserved:
                c = sum(math.prod(t["shape"]) for t in targets)
                preserved_coeffs += c
                slot_receipts.append({
                    "slot_id": sid, "layer": l_idx, "slot": s_idx, "action": "PRESERVE",
                    "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev,
                    "coefficients": c, "expansion_blocks": len(old_exp.get(orig_repo, [])),
                    "status": "PRESERVED_COMPATIBLE",
                })
                continue

            oname = f"overlay_L{l_idx}_P{s_idx}.safetensors"
            rname = f"overlay_L{l_idx}_P{s_idx}.receipt.json"
            op = stage_dir / oname
            rp = stage_dir / rname

            # Durable cross-job resume check
            if op.is_file() and rp.is_file():
                prev = json.loads(rp.read_text(encoding="utf-8"))
                if prev.get("parent_sha256") == expected_parent_sha and prev.get("status") == "STAGED_VERIFIED" and sha256_file(op) == prev.get("overlay_sha256"):
                    overlays[oname] = prev["overlay_sha256"]
                    replaced_coeffs += int(prev.get("replaced_coefficients", 0))
                    slot_receipts.append(prev)
                    continue

            if budget_exhausted or (max_slots is not None and processed_this_run >= max_slots):
                slot_receipts.append({
                    "slot_id": sid, "layer": l_idx, "slot": s_idx, "action": "REPLACE",
                    "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev,
                    "status": "PENDING_NEXT_JOB",
                })
                continue
            processed_this_run += 1
            reservation_snapshot = allocator.to_dict()

            anchor_map = (
                {m: (sk, rs, rc) for m, sk, rs, rc in active_anchors[(l_idx, s_idx)][1]}
                if (l_idx, s_idx) in active_anchors
                else {}
            )
            overlay_tensors: dict[str, tuple[list[int], str, bytes]] = {}
            trecords: dict[str, dict[str, Any]] = {}
            slot_errs: list[str] = []
            pending_reservations: list[tuple[str, str, int | None, int | None, int, int | None]] = []

            try:
                target_repo, target_rev, allocator, planned = _plan_verified_slot(
                    extractor, remote_indices, allocator, targets, target_repo, anchor_map, l_idx*11+s_idx*3)
                sid = make_slot_id(l_idx, s_idx, target_repo)
            except DownloadBudgetExceeded:
                budget_exhausted = True
                planned = []
            except Exception as exc:
                slot_errs.append(f"Metadata-only slot plan: {type(exc).__name__}: {exc}")
                planned = []

            slot_resume = _resume_dir(resume_root / f"L{l_idx}_P{s_idx}") if planned else None
            for t, allocation in zip(targets, planned):
                try:
                    tkey, tsk, mname, tshape, tdt = t["key"], t["scale_key"], t["member"], t["shape"], t["dtype"]
                    skey, rs, rc, cs, cc, is_anchor = allocation[:6]
                    adapted = len(allocation) == 8
                    # Bind reuse to the immutable parent, exact source plan and target schema.
                    identity = _resume_identity([expected_parent_sha, t, target_repo, target_rev, list(allocation)])
                    tensor_dir = _resume_dir(slot_resume / identity)
                    expected = {tkey: (tshape, tdt)}
                    if tdt == "I8" and tsk is not None:
                        expected[tsk] = parent_shapes[tsk]
                    cached = _load_completed_tensor(tensor_dir, identity, expected,
                        lambda k: read_local_tensor(parent_dir / parent_idx[k], k, lcache))
                    if cached is not None:
                        values, records = cached
                        tr = records[tkey]
                        if (tr.get("source_repo"), tr.get("source_revision"), tr.get("source_key"),
                            tr.get("row_start"), tr.get("row_count"), tr.get("col_start"), tr.get("col_count"),
                            tr.get("is_anchor")) != (target_repo, target_rev, skey, rs, rc, cs, cc, is_anchor):
                            raise ValueError("Cached tensor source mapping mismatch")
                        if adapted:
                            _verify_norm_initializer(tkey, tr, values[tkey][2], values[tsk][2])
                        elif tr.get("mapping_method") is not None:
                            raise ValueError("Unexpected cached mapping transform")
                        overlay_tensors.update(values)
                        trecords.update(records)
                        extractor.tensor_resume_hits += 1
                        continue
                    extractor.resume_dir = tensor_dir
                    vals, lshape, src_dt, raw_hashes, scale_used = extractor.extract_slice(
                        target_repo, target_rev, skey, row_start=rs, row_count=rc, col_start=cs, col_count=cc
                    )
                    norm_evidence = {}
                    if adapted:
                        if (allocation[6] != _NORM_MAPPING or tuple(lshape) != allocation[7]
                                or not _norm_initializer_allowed(mname, tshape, tdt) or tsk is None
                                or scale_used is not None or src_dt not in ("F32", "F16", "BF16")):
                            raise ValueError("Derived normalization plan drift")
                        source_raw = encode_float_tensor(vals, src_dt)
                        if raw_hashes != [sha256_bytes(source_raw)]:
                            raise ValueError("Source normalization raw digest mismatch")
                        norm_evidence = {"mapping_method": _NORM_MAPPING, "source_shape": lshape,
                                         "source_norm_raw_hex": source_raw.hex()}
                        vals = _norm_gain_values(vals, tshape)
                        lshape = tshape
                    if lshape != tshape:
                        raise ValueError(f"Decoded shape {lshape} != target {tshape} for {tkey}")
                    old_sh, old_dt, old_raw = read_local_tensor(parent_dir / parent_idx[tkey], tkey, lcache)
                    if old_sh != tshape or old_dt != tdt:
                        raise ValueError(f"Parent tensor schema drift on {tkey}")

                    if tdt == "I8" and tsk is not None:
                        q_raw, s_raw, s_shape = quantize_int8_per_channel(vals, tshape)
                        old_ssh, old_sdt, old_sraw = read_local_tensor(parent_dir / parent_idx[tsk], tsk, lcache)
                        if old_ssh != s_shape or old_sdt != "F32":
                            raise ValueError(f"Scale schema drift on {tsk}")
                        if sha256_bytes(old_raw) == sha256_bytes(q_raw) and (not adapted or old_sraw == s_raw):
                            raise ValueError(f"No physical weight replacement on {tkey}")
                        overlay_tensors[tkey] = (tshape, "I8", q_raw)
                        overlay_tensors[tsk] = (s_shape, "F32", s_raw)
                        trecords[tkey] = {
                            "old_sha256": sha256_bytes(old_raw), "new_sha256": sha256_bytes(q_raw),
                            "shape": tshape, "dtype": "I8", "source_repo": target_repo,
                            "source_revision": target_rev, "source_key": skey, "source_dtype": src_dt,
                            "scale_key": scale_used, "row_start": rs, "row_count": rc,
                            "col_start": cs, "col_count": cc, "source_raw_sha256": raw_hashes,
                            "is_anchor": is_anchor, **norm_evidence,
                        }
                        trecords[tsk] = {
                            "old_sha256": sha256_bytes(old_sraw), "new_sha256": sha256_bytes(s_raw),
                            "shape": s_shape, "dtype": "F32",
                        }
                    else:
                        enc_raw = encode_float_tensor(vals, tdt)
                        if sha256_bytes(old_raw) == sha256_bytes(enc_raw):
                            raise ValueError(f"No physical weight replacement on {tkey}")
                        overlay_tensors[tkey] = (tshape, tdt, enc_raw)
                        trecords[tkey] = {
                            "old_sha256": sha256_bytes(old_raw), "new_sha256": sha256_bytes(enc_raw),
                            "shape": tshape, "dtype": tdt, "source_repo": target_repo,
                            "source_revision": target_rev, "source_key": skey, "source_dtype": src_dt,
                            "scale_key": scale_used, "row_start": rs, "row_count": rc,
                            "col_start": cs, "col_count": cc, "source_raw_sha256": raw_hashes,
                            "is_anchor": is_anchor,
                        }
                    _save_completed_tensor(tensor_dir, identity,
                        {k: overlay_tensors[k] for k in expected},
                        {k: trecords[k] for k in expected})
                    extractor.tensor_resume_saved += 1
                except DownloadBudgetExceeded:
                    budget_exhausted = True
                    break
                except Exception as exc:
                    slot_errs.append(f"{t['key']}: {type(exc).__name__}: {exc}")
                    break
                finally:
                    extractor.resume_dir = None

            if budget_exhausted:
                allocator = DisjointSliceAllocator.from_dict(reservation_snapshot)
                slot_receipts.append({
                    "slot_id": sid, "layer": l_idx, "slot": s_idx, "action": "REPLACE",
                    "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev,
                    "status": "PENDING_NEXT_JOB", "reason": "DOWNLOAD_BUDGET_EXHAUSTED",
                })
                continue

            if not targets or slot_errs:
                allocator = DisjointSliceAllocator.from_dict(reservation_snapshot)
                if not targets:
                    slot_errs.append("No physical source targets")
                errors.append({"slot_id": sid, "errors": slot_errs})
                slot_receipts.append({
                    "slot_id": sid, "layer": l_idx, "slot": s_idx, "action": "REPLACE",
                    "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev,
                    "status": "FAILED", "errors": slot_errs,
                })
                continue

            osha = write_safetensors_file(op, overlay_tensors, verify_readback=True)
            rc_val = sum(math.prod(t["shape"]) for t in targets)
            rec = {
                "slot_id": sid, "layer": l_idx, "slot": s_idx, "action": "REPLACE",
                "original_repo": orig_repo, "target_repo": target_repo, "target_revision": target_rev,
                "parent_sha256": expected_parent_sha, "overlay_file": oname, "overlay_sha256": osha,
                "preferred_repo": preferred_repo, "source_fallback": target_repo != preferred_repo,
                "replaced_coefficients": rc_val, "expansion_blocks": len(old_exp.get(orig_repo, [])),
                "tensor_records": trecords, "status": "STAGED_VERIFIED",
            }
            # Persist receipt and durable allocator state atomically after every completed slot.
            atomic_write_json(rp, rec)
            atomic_write_json(alloc_path, allocator.to_dict())
            if slot_resume is not None:
                shutil.rmtree(slot_resume)
            overlays[oname] = osha
            replaced_coeffs += rc_val
            slot_receipts.append(rec)

    if sha256_file(parent_dir / "provenance_manifest.json") != expected_parent_sha:
        raise RuntimeError("Immutable parent manifest changed during extraction")

    pending_count = sum(1 for r in slot_receipts if r.get("status") == "PENDING_NEXT_JOB")
    complete = (len(errors) == 0 and pending_count == 0)
    if complete and strict_counts and {r["target_repo"] for r in slot_receipts} != set(APPROVED_SOURCES):
        errors.append({"slot_id": "source_coverage", "errors": ["Not all four approved sources represented"]})
        complete = False
    status = "STAGE_COMPLETE_READY_TO_PUBLISH" if complete else ("STAGE_IN_PROGRESS_RESUMABLE" if (len(errors) == 0 and pending_count > 0) else "STAGE_PARTIAL_OR_BLOCKED")
    stage_manifest = {
        "schema": MIGRATION_SCHEMA,
        "status": status,
        "parent_sha256": expected_parent_sha,
        "stage_dir": str(stage_dir),
        "total_slots": total_slots,
        "total_expansion_blocks": total_expansions,
        "pending_slots": pending_count,
        "overlays": overlays,
        "replaced_coefficients": replaced_coeffs,
        "derived_norm_coefficients": _derived_norm_count(slot_receipts),
        "direct_source_coefficients": replaced_coeffs - _derived_norm_count(slot_receipts),
        "preserved_coefficients": preserved_coeffs,
        "bytes_downloaded": extractor.used_bytes,
        "byte_budget": byte_budget,
        "budget_exhausted": budget_exhausted,
        "http_requests": extractor.requests,
        "cache_hits": extractor.cache_hits,
        "range_bytes_reused": extractor.range_bytes_reused,
        "range_bytes_persisted": extractor.range_bytes_persisted,
        "tensor_resume_hits": extractor.tensor_resume_hits,
        "tensor_resume_saved": extractor.tensor_resume_saved,
        "per_repo_bytes": extractor.per_repo_bytes,
        "slot_receipts": slot_receipts,
        "errors": errors,
        "original_checkpoint_writes": 0,
        "promoted": False,
    }
    atomic_write_json(stage_dir / "stage_manifest.json", stage_manifest)

    if mode == "extract_only" or not complete:
        return stage_manifest
    try:
        pub = _publish_from_stage()
        return {"status": "EXTRACTED_AND_PUBLISHED", "stage_status": status, "publish": pub, "promoted": False}
    except PermissionError as exc:
        return {
            "status": "STAGE_COMPLETE_PUBLISH_BLOCKED_EACCES",
            "stage_dir": str(stage_dir),
            "stage_manifest": str(stage_dir / "stage_manifest.json"),
            "publish_dir": str(publish_dir),
            "error": str(exc),
            "next_step": "Run mode=publish_only using the dedicated checkpoint-sync writer identity.",
            "promoted": False,
        }


def _emit(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    try:
        dbutils.notebook.exit(text)  # type: ignore[name-defined]
    except NameError:
        print(text)



# This entry is intentionally immutable: caller cannot supply a mode or write target.
STAGE_PATH = Path("/Volumes/workspace/default/vincent_checkpoint_sync/_staging/four_source_pr146_cbecca1")
PUBLISH_PATH = Path("/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1")
PARENT_PATH = Path("/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b")
# Databricks current_user() returns an application UUID for service principals,
# not their mutable display name. Pin the owner-authorized UUID, never a widget.
WRITER_PRINCIPAL = "18be4dba-8724-4a92-aae1-461d83bb3e1b"

def check_writer_authorization(session):
    """Verify the actual SQL session identity and its explicit volume grants."""
    principal = str(session.sql("SELECT current_user() AS principal").collect()[0]["principal"])
    if principal.casefold() != WRITER_PRINCIPAL:
        return "RUN_AS_NOT_VERIFIED_DEDICATED_WRITER"
    for volume, required, failure in (
        ("workspace.default.vincent_parent_readonly", {"READ VOLUME"}, "PARENT_READ_VOLUME_GRANT_NOT_VERIFIED"),
        ("workspace.default.vincent_checkpoint_sync", {"READ VOLUME", "WRITE VOLUME"}, "SYNC_READ_WRITE_VOLUME_GRANTS_NOT_VERIFIED"),
    ):
        # A principal may inspect its own grants without broad metadata privileges.
        # The identity and object names are hard-coded, never caller supplied.
        rows = session.sql("SHOW GRANTS `" + WRITER_PRINCIPAL + "` ON VOLUME " + volume).collect()
        direct = set()
        for row in rows:
            fields = {str(k).lower().replace("_", ""): v for k, v in row.asDict().items()}
            if str(fields.get("principal", "")).casefold() != WRITER_PRINCIPAL:
                continue
            action = str(fields.get("actiontype", fields.get("privilege", ""))).upper()
            if action.startswith("DENY"):
                return failure
            # SHOW GRANTS can include inherited permissions. Require a grant
            # attached to this volume, not to the enclosing catalog/schema.
            if (str(fields.get("objecttype", "")).upper() == "VOLUME"
                    and str(fields.get("objectkey", "")).casefold() in (volume, volume.rsplit(".", 1)[-1])):
                direct.add(action)
        if not required.issubset(direct):
            return failure
    return None

def _main() -> None:
    try:
        session = globals().get("spark")
        if session is None:
            from pyspark.sql import SparkSession
            session = SparkSession.getActiveSession()
        if session is None:
            raise RuntimeError("Spark session unavailable")
        reason = check_writer_authorization(session)
    except Exception as exc:
        reason = "AUTHORIZATION_QUERY_UNAVAILABLE:" + type(exc).__name__
    if reason:
        _emit({"status": "FOUR_SOURCE_EXTRACTION_AUTHORIZATION_HOLD_" + reason.split(":", 1)[0], "verdict": "HOLD",
               "stopped_reason": reason, "quality_gate": {"status": "HOLD", "failed": [reason]},
               "original_checkpoint_writes": 0, "download_bytes": 0, "promotion_allowed": False,
               "quality_claim_allowed": False, "promoted": False})
        return
    try:
        for path in (STAGE_PATH, PUBLISH_PATH, PARENT_PATH):
            if path.resolve() != path or path.is_symlink():
                raise ValueError("Unsafe fixed path")
        if PUBLISH_PATH.exists():
            raise FileExistsError("Existing candidate; separate verification required")
        result = run_migration(mode="extract_only", parent_dir=PARENT_PATH, stage_dir=STAGE_PATH,
                               publish_dir=PUBLISH_PATH, byte_budget=256 * 1024 * 1024,
                               expected_parent_sha=PARENT_SHA256, strict_counts=True)
        status = result["status"]
        complete = status == "STAGE_COMPLETE_READY_TO_PUBLISH"
        errors = result.get("errors", [])
        reason = None if complete else ("STAGE_ERRORS:" + str(errors[0].get("errors", ["unknown"])[0])[:500] if errors else status)
        metrics = {"pending_slots": result.get("pending_slots"), "staged_slots": len(result.get("overlays", {})),
                   "bytes_downloaded": result.get("bytes_downloaded"), "error_slots": len(errors),
                   "http_requests": result.get("http_requests"), "byte_budget": result.get("byte_budget"),
                   "range_bytes_reused": result.get("range_bytes_reused"),
                   "range_bytes_persisted": result.get("range_bytes_persisted"),
                   "tensor_resume_hits": result.get("tensor_resume_hits"),
                   "tensor_resume_saved": result.get("tensor_resume_saved"),
                   "derived_norm_coefficients": result.get("derived_norm_coefficients")}
        payload = {"status": status, "verdict": "PASS" if complete else "HOLD", "stopped_reason": reason,
               "quality_gate": {"status": "PASS" if complete else "HOLD", "failed": [] if complete else [status],
                                "metrics": metrics}, "diagnostic_metrics": metrics,
               "stage_dir": str(STAGE_PATH), "runtime_principal_uuid": WRITER_PRINCIPAL,
               "authorization_verified": True, "original_checkpoint_writes": 0,
               "download_bytes": result.get("bytes_downloaded"), "per_repo_bytes": result.get("per_repo_bytes", {}),
               "budget_exhausted": result.get("budget_exhausted", False),
               "promotion_allowed": False, "quality_claim_allowed": False, "promoted": False}
    except Exception as exc:
        payload = {"status": "FOUR_SOURCE_EXTRACTION_HOLD", "verdict": "HOLD",
               "stopped_reason": "EXTRACTION:" + type(exc).__name__ + ":" + str(exc)[:300],
               "runtime_principal_uuid": WRITER_PRINCIPAL, "authorization_verified": True,
               "quality_gate": {"status": "HOLD", "failed": ["EXTRACTION:" + type(exc).__name__]},
               "original_checkpoint_writes": 0, "promotion_allowed": False, "quality_claim_allowed": False,
               "promoted": False}
    _emit(payload)

if __name__ == "__main__":
    _main()
