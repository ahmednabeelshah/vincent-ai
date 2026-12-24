"""Content-addressed, integrity-checked storage for derived bridge-fold tensors."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import secrets
import stat
import struct
from typing import Mapping

import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors

_MAGIC = b"VCA2\r\n\x1a\n"
_PREFIX = struct.Struct(">Q")
_SCHEMA = 2
_DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)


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
    """Single-file safetensors cache rooted at a pinned directory descriptor."""

    def __init__(self, root: str | os.PathLike):
        self.root = os.fspath(root)
        os.makedirs(self.root, mode=0o700, exist_ok=True)
        try:
            self._dir_fd = os.open(self.root, _DIRECTORY_FLAGS)
        except OSError as exc:
            raise ValueError("cache root must be a real, non-symlink directory") from exc
        if not stat.S_ISDIR(os.fstat(self._dir_fd).st_mode):
            os.close(self._dir_fd)
            raise ValueError("cache root must be a directory")
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            os.close(self._dir_fd)
            self._closed = True

    def _filename(self, key: str) -> str:
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache key must be a lowercase SHA-256 hex digest")
        if self._closed:
            raise ValueError("cache store is closed")
        return key + ".vca"

    @staticmethod
    def _validate_payload(tensors):
        if not isinstance(tensors, dict) or not tensors:
            raise ArtifactIntegrityError("artifact payload must be a non-empty tensor mapping")
        for name, tensor in tensors.items():
            if not isinstance(name, str) or not name or not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise ArtifactIntegrityError("artifact payload contains an invalid tensor entry")
        return tensors

    def _existing_entry(self, filename: str):
        try:
            info = os.stat(filename, dir_fd=self._dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactIntegrityError("cache entry must be a regular, non-symlink file")
        return True

    def get(self, key: str, *, key_tensors: Mapping[str, torch.Tensor] | None = None, metadata: Mapping | None = None):
        filename = self._filename(key)
        if key_tensors is not None and generate_key(key_tensors, metadata) != key:
            raise ValueError("requested key does not match source tensor contents and metadata")
        try:
            fd = os.open(filename, _READ_FLAGS, dir_fd=self._dir_fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise ArtifactIntegrityError("refusing symlink cache entry") from exc
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ArtifactIntegrityError("cache entry must be a regular file")
            with os.fdopen(fd, "rb", closefd=False) as stream:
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
            tensors = load_safetensors(payload)
            self._validate_payload(tensors)
            actual = {n: {"dtype": str(t.dtype), "shape": list(t.shape)} for n, t in sorted(tensors.items())}
            if actual != header.get("tensors"):
                raise ArtifactIntegrityError("compiled artifact tensor manifest mismatch")
            return tensors
        except ArtifactIntegrityError:
            raise
        except Exception as exc:
            raise ArtifactIntegrityError("compiled artifact could not be decoded or verified") from exc
        finally:
            os.close(fd)

    def put(self, key: str, tensors: Mapping[str, torch.Tensor], metadata: Mapping | None = None, *, key_tensors: Mapping[str, torch.Tensor] | None = None) -> bool:
        filename = self._filename(key)
        clean = {n: t.detach().to(device="cpu").contiguous() for n, t in tensors.items()}
        self._validate_payload(clean)
        meta = dict(metadata or {})
        if generate_key(key_tensors if key_tensors is not None else clean, meta) != key:
            raise ValueError("cache key does not match source tensor contents and metadata")
        if self._existing_entry(filename):
            raise ArtifactIntegrityError("refusing to overwrite an existing cache entry")
        payload = save_safetensors(clean)
        header = {"schema": _SCHEMA, "key": key, "metadata": meta,
                  "payload_sha256": hashlib.sha256(payload).hexdigest(),
                  "tensors": {n: {"dtype": str(t.dtype), "shape": list(t.shape)} for n, t in sorted(clean.items())}}
        header_raw = _canonical(header)
        if len(header_raw) > 1024 * 1024:
            raise ValueError("compiled artifact manifest exceeds 1 MiB")
        temp_name = ".vca-" + secrets.token_hex(16) + ".tmp"
        fd = os.open(temp_name, _WRITE_FLAGS, 0o600, dir_fd=self._dir_fd)
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(_MAGIC)
                stream.write(_PREFIX.pack(len(header_raw)))
                stream.write(header_raw)
                stream.write(payload)
                stream.flush()
                os.fsync(fd)
            # Hard-link publication is atomic and non-replacing: concurrent writers
            # cannot overwrite a completed entry (or race a symlink into place).
            try:
                os.link(temp_name, filename, src_dir_fd=self._dir_fd,
                        dst_dir_fd=self._dir_fd, follow_symlinks=False)
            except FileExistsError:
                raise ArtifactIntegrityError("concurrent cache publication already exists") from None
            os.unlink(temp_name, dir_fd=self._dir_fd)
            os.fsync(self._dir_fd)
        finally:
            os.close(fd)
            try:
                os.unlink(temp_name, dir_fd=self._dir_fd)
            except FileNotFoundError:
                pass
        return True
