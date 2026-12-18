"""Versioned CAS transport for verified native Journal generations.

No network or credentials by default. A backend must deliver atomic,
create-if-absent objects and committed markers, verified private ACLs and
account-specific capacity. A local POSIX implementation is fixture/reference
only; do not assume equivalent semantics on a Databricks FUSE mount.
"""
from dataclasses import dataclass
from hashlib import sha256
from contextlib import closing
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile


CHUNK = 8 * 1024**2
HEX = re.compile(r"[a-f0-9]{64}")
SOURCE = re.compile(r"[a-f0-9]{40}")
MEMBER = re.compile(r"part-[0-9]+\.safetensors|manifest\.json|COMPLETE")
GEN = re.compile(r"g-([0-9]{12})-[a-f0-9]{32}")


class Integrity(ValueError):
    """Missing, malformed, or corrupt immutable object (eligible for fallback)."""


class Capacity(ValueError):
    """Admission exhausted; never interpret as a corrupt checkpoint."""


def check(ok, msg):
    if not ok:
        raise Integrity(msg)


def admit(ok, msg):
    if not ok:
        raise Capacity(msg)


def digest(b):
    return sha256(b).hexdigest()


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def valid_id(s):
    return isinstance(s, str) and HEX.fullmatch(s) is not None


def regular(p):
    check(p.is_file() and not p.is_symlink(), "nonregular journal member")


@dataclass
class Budget:
    """Fresh remaining physical bytes, transfer bytes, objects, manifest and scratch.

    Supplied by the admitted owner/executor. All attempted transfers are charged
    before I/O; an interrupted attempt requires fresh conservative admission.
    Physical allowance counts unique immutable data plus metadata, not logical
    size; existing retained generations and provider overhead must be deducted.
    """
    storage: int
    transfer: int
    objects: int
    manifest: int
    scratch: int

    def __post_init__(self):
        admit(all(type(n) is int and n >= 0 for n in vars(self).values()), "invalid admitted limits")
        admit(self.manifest > 0, "manifest allowance absent")

    def charge(self, *, storage=0, transfer=0, objects=0):
        admit(all(type(n) is int and n >= 0 for n in (storage, transfer, objects)), "invalid charge")
        admit(storage <= self.storage and transfer <= self.transfer and objects <= self.objects,
              "admitted capacity exhausted")
        self.storage -= storage
        self.transfer -= transfer
        self.objects -= objects


class PosixStore:
    """Atomic reference backend for dedicated owner-only POSIX scratch.

    Not a private-volume admission or claim about remote capacity.
    No overwrites. Failed partial writes never become discoverable objects.
    """
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        check(self.root.is_dir() and not self.root.is_symlink() and not self.root.stat().st_mode & 0o077,
              "owner-only store")
        for kind in ("chunks", "commits"):
            p = self.root / kind
            p.mkdir(mode=0o700, exist_ok=True)
            check(p.is_dir() and not p.is_symlink() and not p.stat().st_mode & 0o077, "owner-only namespace")

    def path(self, kind, key):
        check(kind in ("chunks", "commits") and valid_id(key), "CAS address")
        p = self.root / kind / key
        check(not p.parent.is_symlink() and not p.is_symlink(), "unsafe CAS path")
        return p

    def exists(self, kind, key):
        return self.path(kind, key).exists()

    def size(self, kind, key):
        p = self.path(kind, key)
        regular(p)
        return p.stat().st_size

    def read(self, kind, key):
        return self.path(kind, key).open("rb")

    def put(self, kind, key, data):
        check(digest(data) == key, "object identity")
        p = self.path(kind, key)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".uncommitted-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, p)
            except FileExistsError:
                pass  # caller independently verifies bytes
            sync_dir(p.parent)
        finally:
            os.unlink(tmp)


def sync_dir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_exact(store, kind, key, n, budget):
    # Charge expected size, refuse unexpected large objects before streaming.
    try:
        check(store.size(kind, key) == n, "object size")
        budget.charge(transfer=n)
        with closing(store.read(kind, key)) as f:
            # Network streams may return short reads without EOF. Retain no
            # more than one bounded object, and reject an unexpected suffix.
            data = bytearray()
            while len(data) <= n:
                chunk = f.read(n + 1 - len(data))
                if not chunk:
                    break
                check(isinstance(chunk, bytes) and len(chunk) <= n + 1 - len(data),
                      "invalid provider stream")
                data.extend(chunk)
            b = bytes(data)
    except FileNotFoundError as e:
        raise Integrity("missing immutable object") from e
    check(len(b) == n and digest(b) == key, "object integrity")
    return b


def extents(spec, layout):
    """Decode implicit v2 file chunks or explicit tensor-boundary extents."""
    left = spec["size"]
    for item in spec["chunks"]:
        if layout == "tensor":
            check(isinstance(item, dict) and set(item) == {"key", "size"}, "extent schema")
            key, n = item["key"], item["size"]
            check(type(n) is int and 0 < n <= min(CHUNK, left), "extent size")
        else:
            key, n = item, min(CHUNK, left)
        check(n > 0 and valid_id(key), "chunk address")
        yield key, n
        left -= n
    check(not left, "file coverage")


def validate(doc):
    fields = {"version", "binding", "parent", "source", "step", "previous", "chunk_bytes", "files"}
    check(isinstance(doc, dict) and set(doc) in (fields, fields | {"layout"}), "checkpoint schema")
    layout = doc.get("layout", "file")
    check(layout in ("file", "tensor"), "chunk layout")
    check(doc["version"] == 2 and valid_id(doc["binding"]) and valid_id(doc["parent"])
          and isinstance(doc["source"], str) and SOURCE.fullmatch(doc["source"])
          and type(doc["step"]) is int and doc["step"] > 0
          and (doc["previous"] is None or valid_id(doc["previous"]))
          and doc["chunk_bytes"] == CHUNK, "checkpoint lineage")
    files = doc["files"]
    check(isinstance(files, dict) and {"manifest.json", "COMPLETE"} <= set(files)
          and len(files) > 2, "checkpoint membership")
    unique = {}
    for name, spec in files.items():
        check(isinstance(name, str) and MEMBER.fullmatch(name) and isinstance(spec, dict)
              and set(spec) == {"size", "sha256", "chunks"}
              and type(spec["size"]) is int and spec["size"] > 0 and valid_id(spec["sha256"])
              and isinstance(spec["chunks"], list) and bool(spec["chunks"]), "file schema")
        if layout == "file":
            check(len(spec["chunks"]) == (spec["size"] + CHUNK - 1) // CHUNK, "file chunk count")
        for key, n in extents(spec, layout):
            check(unique.setdefault(key, n) == n, "chunk schema")
    check(files["COMPLETE"]["size"] == 64, "native marker size")
    return unique


def ranges(path, layout, budget):
    """Byte-exact partition at safetensors data boundaries, independent of packing.

    Header is also preserved exactly. No tensor materialization or decoding;
    native Journal remains responsible for dtype, shape and optimizer semantics.
    """
    size = path.stat().st_size
    if layout == "file" or not path.name.endswith(".safetensors"):
        yield (0, size)
        return
    with path.open("rb") as stream:
        raw = stream.read(8)
        check(len(raw) == 8, "safetensors header")
        n = struct.unpack("<Q", raw)[0]
        admit(n <= budget.manifest, "safetensors header allowance")
        check(0 < n <= size - 8, "safetensors header length")
        try:
            doc = json.loads(stream.read(n))
            check(isinstance(doc, dict), "safetensors header schema")
            offsets = []
            for name, info in doc.items():
                if name == "__metadata__":
                    continue
                a, b = info["data_offsets"]
                check(type(a) is int and type(b) is int and 0 <= a <= b <= size-8-n,
                      "safetensors offsets")
                if a != b:
                    offsets.append((a,b))
        except (KeyError, TypeError, UnicodeError, ValueError) as e:
            raise Integrity("invalid safetensors extents") from e
    yield (0, 8+n)
    offset = 0
    for a,b in sorted(offsets):
        check(a == offset, "safetensors data gap or overlap")
        yield (8+n+a, b-a)
        offset = b
    check(offset == size-8-n, "safetensors data coverage")


def scan(folder, *, binding, parent, source, previous, budget, layout="file"):
    """Read committed native files in chunks; retain only chunk indices in RAM."""
    check(layout in ("file", "tensor"), "chunk layout")
    folder = Path(folder)
    check(folder.is_dir() and not folder.is_symlink(), "generation path")
    match = GEN.fullmatch(folder.name)
    check(match, "native generation name")
    mf, marker = folder / "manifest.json", folder / "COMPLETE"
    regular(mf)
    regular(marker)
    admit(mf.stat().st_size <= budget.manifest, "native manifest exceeds admitted memory")
    check(marker.stat().st_size == 64, "native marker size")
    native_bytes = mf.read_bytes()
    try:
        native = json.loads(native_bytes)
    except (UnicodeError, ValueError) as e:
        raise Integrity("native manifest parse") from e
    check(marker.read_text() == digest(native_bytes) and native["identity"] == binding
          and native["step"] == int(match[1]), "native manifest binding")
    check(set(p.name for p in folder.iterdir()) == set(native["files"]) | {"manifest.json", "COMPLETE"},
          "native membership")
    files = {}
    locations = {}
    indexed = 0
    for name in sorted(set(native["files"]) | {"manifest.json", "COMPLETE"}):
        check(MEMBER.fullmatch(name), "native member")
        p = folder / name
        regular(p)
        h, chunks, size = sha256(), [], 0
        with p.open("rb") as f:
            for offset, length in ranges(p, layout, budget):
                check(offset == size, "invalid extent order")
                for _ in range(0, length, CHUNK):
                    n = min(CHUNK, offset+length-size)
                    b = f.read(n)
                    check(len(b) == n, "source truncated")
                    key = digest(b)
                    locations.setdefault(key, (p, size, n))
                    h.update(b)
                    chunks.append({"key": key, "size": n} if layout == "tensor" else key)
                    size += n
                    indexed += 1
                    admit(indexed * (100 if layout == "tensor" else 66) <= budget.manifest,
                          "chunk index too large")
            check(not f.read(1), "source grew")
        files[name] = {"size": size, "sha256": h.hexdigest(), "chunks": chunks}
        if name in native["files"]:
            check([size, h.hexdigest()] == native["files"][name], "native shard corruption")
    check(files["manifest.json"]["sha256"] == digest(native_bytes)
          and files["COMPLETE"]["sha256"] == digest(digest(native_bytes).encode()), "source changed")
    doc = dict(version=2, binding=binding, parent=parent, source=source, previous=previous,
               step=int(match[1]), chunk_bytes=CHUNK, files=files)
    if layout != "file":
        doc["layout"] = layout
    validate(doc)
    admit(len(canonical(doc)) <= budget.manifest, "manifest allowance")
    return doc, locations


def load(store, key, budget):
    check(valid_id(key), "checkpoint identity")
    try:
        n = store.size("commits", key)
    except FileNotFoundError as e:
        raise Integrity("uncommitted generation") from e
    admit(n <= budget.manifest, "manifest allowance")
    raw = read_exact(store, "commits", key, n, budget)
    try:
        doc = json.loads(raw)
        check(canonical(doc) == raw, "noncanonical marker")
        validate(doc)
        return doc
    except (TypeError, KeyError, UnicodeError, ValueError) as e:
        raise Integrity("invalid manifest") from e


def publish(store, folder, *, binding, parent, source, previous, budget, fault=None, layout="file",
            restore_root=None):
    """Verify a native generation before calling. No model mutation or promotion.

    Receipts are never a mutable 'latest' pointer. The caller's exclusive lease
    pins an ordered list of committed IDs, and must retain older roots.
    """
    doc, locations = scan(folder, binding=binding, parent=parent, source=source,
                          previous=previous, budget=budget, layout=layout)
    if previous is not None:
        old = load(store, previous, budget)
        check(old["binding"] == binding and old["parent"] == parent and old["source"] == source
              and old["step"] < doc["step"], "ancestor mismatch")
    unique = validate(doc)
    raw = canonical(doc)
    identity = digest(raw)
    existing = {k for k in unique if store.exists("chunks", k)}
    committed = store.exists("commits", identity)
    incoming = sum(n for k, n in unique.items() if k not in existing)
    new_manifest = 0 if committed else len(raw)
    needed_objects = len(unique) - len(existing) + int(not committed)
    logical = sum(f["size"] for f in doc["files"].values())
    transfer = incoming + sum(unique.values()) + new_manifest + len(raw)
    if restore_root is not None:
        root = Path(restore_root)
        check(root.is_dir() and not root.is_symlink() and not root.stat().st_mode & 0o077,
              "private restore directory")
        check(not (root / f"g-{doc['step']:012d}-{identity[:32]}").exists(),
              "fresh restore required")
        admit(logical <= budget.scratch and logical <= shutil.disk_usage(root).free,
              "reserved restoration capacity")
        transfer += logical + len(raw)  # read the committed manifest and all extents
    admit(incoming + new_manifest <= budget.storage and needed_objects <= budget.objects
          and transfer <= budget.transfer, "full publication and requested restoration budget")
    for k, n in unique.items():
        if k not in existing:
            p, offset, size = locations[k]
            with p.open("rb") as f:
                f.seek(offset)
                b = f.read(size)
            check(size == n and len(b) == n and digest(b) == k, "source changed")
            budget.charge(storage=n, transfer=n, objects=1)
            store.put("chunks", k, b)
        read_exact(store, "chunks", k, n, budget)
        if fault is not None:
            fault("chunk", k)
    if fault is not None:
        fault("before_manifest", identity)
    if not committed:
        budget.charge(storage=len(raw), transfer=len(raw), objects=1)
        store.put("commits", identity, raw)
    check(load(store, identity, budget) == doc, "commit readback")
    return identity, {"logical_bytes": sum(f["size"] for f in doc["files"].values()),
                      "unique_bytes": sum(unique.values()), "new_payload_bytes": incoming,
                      "new_objects": needed_objects, "manifest_bytes": len(raw),
                      "reused_chunks": len(existing)}


def restore(store, key, target_root, *, binding, parent, source, budget):
    """Stream into a fresh local native Journal generation, atomic after integrity."""
    doc = load(store, key, budget)
    check((doc["binding"], doc["parent"], doc["source"]) == (binding, parent, source), "foreign lineage")
    total = sum(f["size"] for f in doc["files"].values())
    root = Path(target_root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(root.is_dir() and not root.is_symlink() and not root.stat().st_mode & 0o077, "private restore directory")
    admit(total <= budget.scratch and total <= shutil.disk_usage(root).free
          and total <= budget.transfer, "restore capacity")
    name = f"g-{doc['step']:012d}-{key[:32]}"
    target = root / name
    check(not target.exists() and not target.is_symlink(), "fresh restore required")
    with tempfile.TemporaryDirectory(dir=root, prefix=".cas-restore-") as temp:
        stage = Path(temp) / name
        stage.mkdir(mode=0o700)
        for n, spec in doc["files"].items():
            left, h = spec["size"], sha256()
            with (stage / n).open("xb") as f:
                for k, length in extents(spec, doc.get("layout", "file")):
                    b = read_exact(store, "chunks", k, length, budget)
                    h.update(b)
                    f.write(b)
                    left -= len(b)
                check(not left and h.hexdigest() == spec["sha256"], "restored file hash")
                f.flush()
                os.fsync(f.fileno())
        admit(doc["files"]["manifest.json"]["size"] <= budget.manifest, "native manifest allowance")
        try:
            native = json.loads((stage / "manifest.json").read_bytes())
        except (UnicodeError, ValueError) as e:
            raise Integrity("restored native manifest parse") from e
        check(isinstance(native, dict) and isinstance(native.get("files"), dict)
              and (stage / "COMPLETE").read_text() == doc["files"]["manifest.json"]["sha256"]
              and native.get("identity") == binding and native.get("step") == doc["step"],
              "restored native binding")
        # A cryptographically valid CAS manifest is not sufficient: it must
        # describe exactly the native generation that its COMPLETE marker binds.
        native_files = native["files"]
        check(set(native_files) == set(doc["files"]) - {"manifest.json", "COMPLETE"},
              "restored native membership")
        for name, declared in native_files.items():
            spec = doc["files"][name]
            check(declared == [spec["size"], spec["sha256"]], "restored native shard binding")
        sync_dir(stage)
        # Exclusive executor/Journal lease required. Never replace an existing generation.
        check(not target.exists(), "restore collision")
        os.rename(stage, target)
        sync_dir(root)
    budget.scratch -= total
    return target, doc


def restore_first(store, ordered_ids, target_root, *, binding, parent, source, budget):
    """Caller-pinned newest-to-oldest candidates, no silent restart or auto promotion."""
    failures = []
    for key in ordered_ids:
        try:
            path, doc = restore(store, key, target_root, binding=binding, parent=parent,
                                source=source, budget=budget)
            return path, doc, failures
        except Integrity:
            failures.append(key)
    raise Integrity("no verified committed generation")


def publish_and_restore(store, folder, target_root, *, binding, parent, source,
                        previous, budget, layout="tensor"):
    """Admit publication AND independent byte-exact restore before the first write.

    Caller must hold the same exclusive private executor lease until both
    complete. Native optimizer/model continuation is a separate required test.
    A failure after publication leaves the immutable root intact; the caller
    may retry exact restoration after fresh admission, never silently promote.
    """
    root = Path(target_root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    identity, publication = publish(store, folder, binding=binding, parent=parent,
        source=source, previous=previous, budget=budget, layout=layout, restore_root=root)
    restored, doc = restore(store, identity, root, binding=binding, parent=parent,
                            source=source, budget=budget)
    return identity, restored, dict(publication=publication,
        restored_bytes=sum(f["size"] for f in doc["files"].values()),
        byte_exact_verified=True, native_continuation_verified=False,
        automatic_promotion=False)
