"""Restore only the immutable, checksum-pinned V10 checkpoint from bounded private chunks."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path("/Volumes/workspace/default/vincent_checkpoints")
PARENT = ROOT / "v11-parent-v10-482adcf4"
EXPECTED = "482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566"
TOTAL = 839101659
CHUNK = 12 * 1024 * 1024
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")

def digest_file(path):
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            size += len(b)
            h.update(b)
    return h.hexdigest(), size

def read_small(path, cap=2 * 1024 * 1024):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= cap:
        raise ValueError("Invalid private metadata")
    return path.read_bytes()

def assemble(parent=PARENT, expected=EXPECTED, total=TOTAL, chunk=CHUNK):
    parent = Path(parent)
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("Invalid private parent directory")
    raw = read_small(parent / "provenance_manifest.json")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Parent manifest identity mismatch")
    manifest = json.loads(raw)
    marker_raw = read_small(parent / "VINCent_SOURCE_COMPLETE.json")
    marker = json.loads(marker_raw)
    files = {**manifest["shard_sha256"], "config.json": manifest["config_sha256"],
             "model.safetensors.index.json": manifest["index_sha256"],
             "tokenizer.json": manifest["tokenizer_file_sha256"],
             "provenance_manifest.json": expected}
    if (marker.get("status") != "PRIVATE_CHECKPOINT_READBACK_VERIFIED" or marker.get("manifest_sha256") != expected
            or marker.get("files") != files or marker.get("bytes") != total or marker.get("public_distribution") is not False
            or not 5 <= len(files) <= 64):
        raise ValueError("Original checkpoint receipt mismatch")
    layout = json.loads(read_small(parent / "VINCent_CHUNK_LAYOUT.json"))
    if (layout.get("manifest_sha256") != expected or layout.get("chunk_bytes") != chunk
            or layout.get("total") != total or set(layout.get("sizes", {})) != set(files)):
        raise ValueError("Chunk layout mismatch")
    sizes = layout["sizes"]
    if sum(sizes.values()) != total:
        raise ValueError("Checkpoint byte budget mismatch")
    for name, wanted in files.items():
        if (not SAFE.fullmatch(name) or ".." in name or not re.fullmatch(r"[a-f0-9]{64}", wanted)
                or type(sizes[name]) is not int or not 0 < sizes[name] <= total):
            raise ValueError("Unsafe checkpoint member")
        target = parent / name
        if target.exists():
            if target.is_symlink() or digest_file(target) != (wanted, sizes[name]):
                raise ValueError("Existing private member differs; no overwrite")
            continue
        if sizes[name] <= chunk:
            raise ValueError("Missing small member")
        # Validate every part and the full original SHA before publishing.
        h = hashlib.sha256()
        remaining = sizes[name]
        parts = []
        for i in range((remaining + chunk - 1) // chunk):
            part = parent / (name + ".part-" + str(i).zfill(4))
            count = min(chunk, remaining)
            if part.is_symlink() or not part.is_file() or part.stat().st_size != count:
                raise ValueError("Missing or incomplete chunk")
            with part.open("rb") as f:
                while True:
                    b = f.read(1024 * 1024)
                    if not b:
                        break
                    h.update(b)
            parts.append(part)
            remaining -= count
        if remaining or h.hexdigest() != wanted:
            raise ValueError("Chunk concatenation checksum mismatch")
        # Exclusive create only; never overwrite original or any prior candidate.
        with target.open("xb") as f:
            for part in parts:
                with part.open("rb") as reader:
                    shutil.copyfileobj(reader, f, length=1024 * 1024)
        if digest_file(target) != (wanted, sizes[name]):
            raise ValueError("Assembled checkpoint readback mismatch")
    complete = parent / "VINCent_COMPLETE.json"
    if complete.exists():
        if read_small(complete) != marker_raw:
            raise ValueError("Existing completion marker differs")
    else:
        with complete.open("xb") as f:
            f.write(marker_raw)
    return {"manifest_sha256": expected, "bytes": total, "verified": True}
