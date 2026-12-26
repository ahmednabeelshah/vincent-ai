"""Pure-Python stdlib tensor codecs and safetensors I/O.

Runs without PyTorch or NumPy so it works in torch-free CPU executors,
GitHub Actions, and local validation environments.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

from .constants import DTYPE_BYTES

_MXFP4_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_MAX_HEADER_BYTES = 16 * 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_little_endian() -> None:
    if struct.pack("=I", 1) != struct.pack("<I", 1):
        raise ValueError("Unsupported big-endian host architecture")


def decode_tensor(raw: bytes, dtype: str) -> list[float]:
    """Decode raw safetensors bytes into float32-compatible Python floats."""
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
                if exp == 0:
                    out.append(sign * math.ldexp(mant / 8.0, -6))
                else:
                    out.append(sign * math.ldexp(1.0 + mant / 8.0, exp - 7))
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
    """Decode FP8 E4M3 weights with block-wise scales (supports 32/64/128 blocks)."""
    if weight_dtype not in ("F8_E4M3", "F8_E4M3FN"):
        raise ValueError(f"Expected FP8 weight dtype, got {weight_dtype}")
    if scale_dtype not in ("F8_E8M0", "F8_E8M0FNU", "F32", "BF16", "F16"):
        raise ValueError(f"Unsupported FP8 scale dtype: {scale_dtype}")
    if len(full_shape) != 2 or len(slice_shape) != 2 or len(scale_shape) != 2:
        raise ValueError("FP8 block scaling requires 2D weight and scale tensors")
    br = math.ceil(full_shape[0] / scale_shape[0])
    bc = math.ceil(full_shape[1] / scale_shape[1])
    if br not in (16, 32, 64, 128) or bc not in (16, 32, 64, 128):
        raise ValueError(f"Unsupported FP8 scale block size ({br}, {bc})")
    w = decode_tensor(weight_raw, weight_dtype)
    s = decode_tensor(scale_raw, scale_dtype)
    if any(not math.isfinite(x) for x in s):
        raise ValueError("Non-finite FP8 block scale encountered")
    rows, cols = slice_shape
    if len(w) != rows * cols:
        raise ValueError("FP8 decoded element count mismatch")
    scale_cols = scale_shape[1]
    out = [0.0] * (rows * cols)
    for r in range(rows):
        sr = (row_start + r) // br
        row_off = r * cols
        scale_row_off = sr * scale_cols
        for c in range(cols):
            sc = (col_start + c) // bc
            out[row_off + c] = w[row_off + c] * s[scale_row_off + sc]
    return out


def decode_mxfp4_group32(
    packed_raw: bytes,
    packed_shape: list[int],
    scale_raw: bytes,
    scale_shape: list[int],
) -> tuple[list[float], list[int]]:
    """Decode OCP MXFP4 (E2M1 low-nibble-first U8 + E8M0 group-32 U8 scales)."""
    if len(packed_shape) != 2 or len(scale_shape) != 2:
        raise ValueError("MXFP4 requires 2D packed weight and scale tensors")
    rows, packed_cols = packed_shape
    if packed_cols % 16 != 0:
        raise ValueError("MXFP4 packed columns must be divisible by 16")
    if scale_shape != [rows, packed_cols // 16]:
        raise ValueError(f"MXFP4 scale shape mismatch: {scale_shape} vs {[rows, packed_cols // 16]}")
    if len(packed_raw) != rows * packed_cols or len(scale_raw) != rows * (packed_cols // 16):
        raise ValueError("MXFP4 raw byte length mismatch")
    logical_cols = packed_cols * 2
    out = [0.0] * (rows * logical_cols)
    scale_cols = scale_shape[1]
    for r in range(rows):
        p_off = r * packed_cols
        s_off = r * scale_cols
        o_off = r * logical_cols
        for c in range(packed_cols):
            b = packed_raw[p_off + c]
            e = scale_raw[s_off + (c // 16)]
            if e == 255:
                raise ValueError("Non-finite E8M0 scale (255) in MXFP4 tensor")
            scale = math.ldexp(1.0, e - 127)
            out[o_off + 2 * c] = _MXFP4_E2M1_LUT[b & 0x0F] * scale
            out[o_off + 2 * c + 1] = _MXFP4_E2M1_LUT[b >> 4] * scale
    return out, [rows, logical_cols]


def encode_float_tensor(values: list[float], dtype: str) -> bytes:
    """Encode Python floats to little-endian raw bytes for F32/F16/BF16."""
    _check_little_endian()
    if any(not math.isfinite(x) for x in values):
        raise ValueError("Cannot encode non-finite tensor values")
    if dtype == "F32":
        return array.array("f", values).tobytes()
    if dtype == "F16":
        return b"".join(struct.pack("<e", x) for x in values)
    if dtype == "BF16":
        out = bytearray(len(values) * 2)
        for i, x in enumerate(values):
            b = struct.pack("<f", x)
            out[2 * i : 2 * i + 2] = b[2:4]
        return bytes(out)
    raise ValueError(f"Unsupported float encode dtype: {dtype}")


def quantize_int8_per_channel(values: list[float], shape: list[int]) -> tuple[bytes, bytes, list[int]]:
    """Quantize 1D or 2D finite nonzero float values to per-row symmetric I8 + F32 scales."""
    _check_little_endian()
    if not values or len(values) != math.prod(shape):
        raise ValueError("Value count does not match shape")
    if any(not math.isfinite(x) for x in values):
        raise ValueError("Non-finite value in source tensor")
    max_global = max(abs(x) for x in values)
    if max_global == 0.0:
        raise ValueError("All-zero source tensor rejected")
    if len(shape) == 2:
        rows, cols = shape
    elif len(shape) == 1:
        rows, cols = 1, shape[0]
    else:
        raise ValueError(f"Unsupported quantization rank: {len(shape)}")
    q_arr = array.array("b")
    s_arr = array.array("f")
    for r in range(rows):
        row = values[r * cols : (r + 1) * cols]
        row_max = max(max(abs(x) for x in row), 1e-8)
        scale = row_max / 127.0
        s_arr.append(scale)
        inv = 1.0 / scale
        for x in row:
            q = round(x * inv)
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            q_arr.append(q)
    return q_arr.tobytes(), s_arr.tobytes(), [rows]


def dequantize_int8_per_channel(q_raw: bytes, scale_raw: bytes, shape: list[int]) -> list[float]:
    """Dequantize per-row symmetric I8 + F32 scales back to float list."""
    _check_little_endian()
    q_vals = [v[0] for v in struct.iter_unpack("<b", q_raw)]
    s_vals = [v[0] for v in struct.iter_unpack("<f", scale_raw)]
    rows = shape[0] if len(shape) == 2 else 1
    cols = shape[1] if len(shape) == 2 else shape[0]
    if len(q_vals) != rows * cols or len(s_vals) != rows:
        raise ValueError("I8 dequantization shape mismatch")
    out = [0.0] * (rows * cols)
    for r in range(rows):
        s = s_vals[r]
        off = r * cols
        for c in range(cols):
            out[off + c] = q_vals[off + c] * s
    return out


def parse_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read and validate a local safetensors header; returns (data_offset, metadata)."""
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length: {p}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if not (0 < hdr_len <= _MAX_HEADER_BYTES) or hdr_len + 8 > file_size:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {p}")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON: {p}")
    meta = json.loads(raw_hdr)
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid safetensors header object: {p}")
    data_size = file_size - hdr_len - 8
    for name, entry in meta.items():
        if name == "__metadata__":
            continue
        a, b = entry["data_offsets"]
        shape = entry["shape"]
        if not (0 <= a <= b <= data_size):
            raise ValueError(f"Out-of-bounds offset for {name} in {p}")
        if any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape for {name} in {p}")
        dt = entry["dtype"]
        if dt in DTYPE_BYTES and (b - a) != math.prod(shape) * DTYPE_BYTES[dt]:
            raise ValueError(f"Byte size mismatch for {name} ({dt} {shape}) in {p}")
    return hdr_len + 8, meta


def read_local_tensor(path: Path, key: str, *, header_cache: dict[Path, tuple[int, dict[str, Any]]] | None = None) -> tuple[list[int], str, bytes]:
    """Read a single tensor from a local safetensors file without loading the shard."""
    p = Path(path)
    if header_cache is not None and p in header_cache:
        offset, meta = header_cache[p]
    else:
        offset, meta = parse_safetensors_header(p)
        if header_cache is not None:
            header_cache[p] = (offset, meta)
    entry = meta[key]
    a, b = entry["data_offsets"]
    with p.open("rb") as fh:
        fh.seek(offset + a)
        raw = fh.read(b - a)
    if len(raw) != b - a:
        raise ValueError(f"Truncated tensor read for {key} in {p}")
    return list(entry["shape"]), str(entry["dtype"]), raw


def write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[list[int], str, bytes]],
    *,
    metadata: dict[str, str] | None = None,
    verify_readback: bool = True,
) -> str:
    """Atomically write a safetensors file with optional full readback check."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    ordered = sorted(tensors.keys())
    offset = 0
    for key in ordered:
        shape, dtype, raw = tensors[key]
        if dtype in DTYPE_BYTES and len(raw) != math.prod(shape) * DTYPE_BYTES[dtype]:
            raise ValueError(f"Tensor {key} byte length mismatch for {dtype} {shape}")
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for key in ordered:
            fh.write(tensors[key][2])
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    if verify_readback:
        cache: dict[Path, tuple[int, dict[str, Any]]] = {}
        _, meta = parse_safetensors_header(p)
        actual_keys = {k for k in meta if k != "__metadata__"}
        if actual_keys != set(ordered):
            raise ValueError(f"Safetensors key mismatch on readback: {p}")
        for key in ordered:
            if read_local_tensor(p, key, header_cache=cache) != (list(tensors[key][0]), str(tensors[key][1]), tensors[key][2]):
                raise ValueError(f"Safetensors payload mismatch on readback for {key}")
    return sha256_file(p)
