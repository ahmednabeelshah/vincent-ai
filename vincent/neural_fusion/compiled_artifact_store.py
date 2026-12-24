"""Content-addressed, integrity-checked storage for derived bridge-fold tensors."""
from __future__ import annotations
import hashlib, io, json, os, struct, tempfile
from pathlib import Path
from typing import Mapping
import torch

_MAGIC = b"VCA1\r\n\x1a\n"
_PREFIX = struct.Struct(">Q")
_SCHEMA = 1

class ArtifactIntegrityError(RuntimeError):
    """A present cache entry failed integrity or schema validation."""

def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise TypeError("compiled artifacts must be dense strided tensors")
    return tensor.detach().to(device="cpu").contiguous().view(torch.uint8).numpy().tobytes()

def generate_key(tensors: Mapping[str, torch.Tensor], metadata: Mapping | None = None) -> str:
    """Hash names, dtype, shape, every tensor byte, and canonical build metadata."""
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("at least one named tensor is required")
    digest = hashlib.sha256(b"vincent-compiled-artifact-key-v1\0")
    digest.update(_canonical(dict(metadata or {})))
    for name in sorted(tensors):
        if not isinstance(name, str) or not name:
            raise ValueError("tensor names must be non-empty strings")
        tensor = tensors[name]
        raw = _tensor_bytes(tensor)
        digest.update(_canonical({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape), "nbytes": len(raw)}))
        digest.update(b"\0")
        digest.update(raw)
    return digest.hexdigest()

class CompiledArtifactStore:
    """Single-file atomic cache. A complete entry is visible or no entry is."""
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError("cache root must be a real directory")

    def _path(self, key: str) -> Path:
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache key must be a lowercase SHA-256 hex digest")
        return self.root / (key + ".vca")

    @staticmethod
    def _validate_payload(tensors):
        if not isinstance(tensors, dict) or not tensors:
            raise ArtifactIntegrityError("artifact payload must be a non-empty tensor mapping")
        for name, tensor in tensors.items():
            if not isinstance(name, str) or not name or not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise ArtifactIntegrityError("artifact payload contains an invalid tensor entry")
        return tensors

    def get(self, key: str, *, key_tensors: Mapping[str, torch.Tensor] | None = None, metadata: Mapping | None = None):
        if key_tensors is not None and generate_key(key_tensors, metadata) != key:
            raise ValueError("requested key does not match source tensor contents and metadata")
        path = self._path(key)
        if not path.exists():
            return None
        try:
            with path.open("rb") as stream:
                if stream.read(len(_MAGIC)) != _MAGIC:
                    raise ArtifactIntegrityError("compiled artifact magic mismatch")
                raw_len = stream.read(_PREFIX.size)
                if len(raw_len) != _PREFIX.size:
                    raise ArtifactIntegrityError("compiled artifact header length is truncated")
                header_len = _PREFIX.unpack(raw_len)[0]
                if header_len <= 0 or header_len > 1024 * 1024:
                    raise ArtifactIntegrityError("compiled artifact header length is invalid")
                header_raw = stream.read(header_len)
                if len(header_raw) != header_len:
                    raise ArtifactIntegrityError("compiled artifact header is truncated")
                payload = stream.read()
            header = json.loads(header_raw.decode("utf-8"))
            if header.get("schema") != _SCHEMA or header.get("key") != key:
                raise ArtifactIntegrityError("compiled artifact schema or key mismatch")
            if metadata is not None and header.get("metadata") != dict(metadata):
                raise ArtifactIntegrityError("compiled artifact build metadata mismatch")
            if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
                raise ArtifactIntegrityError("compiled artifact payload checksum mismatch")
            tensors = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
            self._validate_payload(tensors)
            actual = {n: {"dtype": str(t.dtype), "shape": list(t.shape)} for n, t in sorted(tensors.items())}
            if actual != header.get("tensors"):
                raise ArtifactIntegrityError("compiled artifact tensor manifest mismatch")
            return tensors
        except ArtifactIntegrityError:
            raise
        except Exception as exc:
            raise ArtifactIntegrityError("compiled artifact could not be decoded or verified") from exc

    def put(self, key: str, tensors: Mapping[str, torch.Tensor], metadata: Mapping | None = None, *, key_tensors: Mapping[str, torch.Tensor] | None = None) -> bool:
        path = self._path(key)
        clean = {n: t.detach().to(device="cpu").contiguous() for n, t in tensors.items()}
        self._validate_payload(clean)
        meta = dict(metadata or {})
        if generate_key(key_tensors if key_tensors is not None else clean, meta) != key:
            raise ValueError("cache key does not match source tensor contents and metadata")
        buffer = io.BytesIO()
        torch.save(clean, buffer)
        payload = buffer.getvalue()
        header = {"schema": _SCHEMA, "key": key, "metadata": meta,
                  "payload_sha256": hashlib.sha256(payload).hexdigest(),
                  "tensors": {n: {"dtype": str(t.dtype), "shape": list(t.shape)} for n, t in sorted(clean.items())}}
        header_raw = _canonical(header)
        if len(header_raw) > 1024 * 1024:
            raise ValueError("compiled artifact manifest exceeds 1 MiB")
        fd, temp_name = tempfile.mkstemp(prefix=".vca-", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(_MAGIC); stream.write(_PREFIX.pack(len(header_raw)))
                stream.write(header_raw); stream.write(payload); stream.flush(); os.fsync(stream.fileno())
            os.replace(temp_name, path)
            try:
                dir_fd = os.open(self.root, os.O_RDONLY)
                try: os.fsync(dir_fd)
                finally: os.close(dir_fd)
            except OSError:
                pass
        finally:
            if os.path.exists(temp_name): os.unlink(temp_name)
        return True
