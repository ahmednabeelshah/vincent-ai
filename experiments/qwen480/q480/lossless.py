"""Experimental independently compressed byte blocks for lossless artifact research.

This utility is not connected to the Qwen weight reader and must only be exercised
on synthetic fixtures until a full pinned BF16 artifact transform is explicitly
authorized. It demonstrates the manifest required for exact block-range decoding.
"""
import hashlib
import zlib


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def encode_blocks(data, *, block_size=1 << 20, level=6):
    """Return (concatenated independently compressed blocks, JSON-safe manifest)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    if type(block_size) is not int or not 4096 <= block_size <= 64 << 20:
        raise ValueError("block_size outside reviewed range")
    if type(level) is not int or not 0 <= level <= 9:
        raise ValueError("invalid zlib compression level")
    raw = bytes(data)
    payload, blocks = bytearray(), []
    for index, offset in enumerate(range(0, len(raw), block_size)):
        chunk = raw[offset:offset + block_size]
        compressed = zlib.compress(chunk, level)
        start = len(payload)
        payload.extend(compressed)
        blocks.append({
            "index": index,
            "original_offset": offset,
            "original_length": len(chunk),
            "compressed_offset": start,
            "compressed_length": len(compressed),
            "original_sha256": _sha(chunk),
            "compressed_sha256": _sha(compressed),
        })
    manifest = {
        "schema": "qwen480-lossless-block-artifact-v1",
        "codec": "zlib",
        "block_size": block_size,
        "original_size": len(raw),
        "original_sha256": _sha(raw),
        "compressed_size": len(payload),
        "compressed_sha256": _sha(payload),
        "block_count": len(blocks),
        "blocks": blocks,
    }
    return bytes(payload), manifest


def decode_block(payload, manifest, index):
    """Decode one indexed block with strict bounds and both source checksums."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    if not isinstance(manifest, dict) or manifest.get("schema") != "qwen480-lossless-block-artifact-v1":
        raise ValueError("unsupported compression manifest")
    if manifest.get("codec") != "zlib":
        raise ValueError("unsupported compression codec")
    blocks = manifest.get("blocks")
    if not isinstance(blocks, list) or type(index) is not int or not 0 <= index < len(blocks):
        raise ValueError("invalid block index")
    compressed = bytes(payload)
    record = blocks[index]
    start, length = record["compressed_offset"], record["compressed_length"]
    expected_length = record["original_length"]
    if (type(start) is not int or type(length) is not int or type(expected_length) is not int
            or start < 0 or length <= 0 or expected_length < 0
            or start + length > len(compressed)):
        raise ValueError("invalid compressed block bounds")
    segment = compressed[start:start + length]
    if _sha(segment) != record["compressed_sha256"]:
        raise IOError("compressed block digest mismatch")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(segment, expected_length + 1)
    if len(raw) != expected_length or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise IOError("decompressed block length or framing mismatch")
    if _sha(raw) != record["original_sha256"]:
        raise IOError("original block digest mismatch")
    return raw


def decode_all(payload, manifest):
    """Restore the whole original byte sequence and verify its global checksum."""
    compressed = bytes(payload)
    if len(compressed) != manifest.get("compressed_size") or _sha(compressed) != manifest.get("compressed_sha256"):
        raise IOError("compressed artifact size or digest mismatch")
    raw = b"".join(decode_block(compressed, manifest, i)
                   for i in range(manifest["block_count"]))
    if len(raw) != manifest.get("original_size") or _sha(raw) != manifest.get("original_sha256"):
        raise IOError("restored artifact size or digest mismatch")
    return raw
