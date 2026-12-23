"""Model registry with versioning, aliases and a promotion gate.

models.yaml:
  models:
    vincent-1:
      default: stable            # alias used when the client sends model="vincent-1"
      versions:
        v1: {backend: transformers, path: /dbfs/vincent/v1, base: Qwen/Qwen3-32B, eval: {macro_acc: 0.61}, promoted: true}
      aliases: {stable: v1, latest: v1}
Client selects `vincent-1`, `vincent-1@v1`, or `vincent-1@latest`. Backends are built lazily and cached.
`promote()` refuses to move `stable` unless the candidate's recorded eval passed the regression gate vs the current stable.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import yaml

from .backends import BackendBase, MockBackend, TransformersBackend, UpstreamBackend
from .local_backend import DEFAULT_MODEL, DEFAULT_URL, LocalCoderBackend


class RegistryError(KeyError):
    pass


class ModelRegistry:
    def __init__(self, spec: Optional[Dict[str, Any]] = None, factories: Optional[Dict[str, Callable[..., BackendBase]]] = None):
        self.spec = spec or {"models": {}}
        self.factories: Dict[str, Callable[..., BackendBase]] = {
            "mock": lambda **kw: MockBackend(**{k: v for k, v in kw.items() if k == "reply"}),
            "transformers": lambda **kw: TransformersBackend(kw["path"], **{k: v for k, v in kw.items() if k in ("dtype", "device")}),
            "upstream": lambda **kw: UpstreamBackend(kw["base_url"], kw["served_model"], kw.get("api_key", "")),
            "local": lambda **kw: LocalCoderBackend(kw.get("base_url", DEFAULT_URL), kw.get("served_model", DEFAULT_MODEL)),
            **(factories or {})}
        self._cache: Dict[Tuple[str, str], BackendBase] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_file(cls, path: Path, **kw) -> "ModelRegistry":
        return cls(yaml.safe_load(Path(path).read_text()), **kw)

    def ids(self):
        out = []
        for name, m in self.spec["models"].items():
            out.append(name)
            out += [f"{name}@{v}" for v in list(m["versions"]) + list(m.get("aliases", {}))]
        return out

    def resolve(self, model_id: str) -> Tuple[str, str]:
        name, _, ver = model_id.partition("@")
        m = self.spec["models"].get(name)
        if not m:
            raise RegistryError(f"unknown model '{model_id}'")
        ver = ver or m.get("default", "stable")
        ver = m.get("aliases", {}).get(ver, ver)
        if ver not in m["versions"]:
            raise RegistryError(f"unknown version '{ver}' for '{name}'")
        return name, ver

    def get(self, model_id: str) -> Tuple[str, BackendBase, Dict[str, Any]]:
        name, ver = self.resolve(model_id)
        meta = self.spec["models"][name]["versions"][ver]
        with self._lock:
            if (name, ver) not in self._cache:
                cfg = {k: v for k, v in meta.items() if k not in ("eval", "promoted", "base", "notes")}
                self._cache[(name, ver)] = self.factories[meta["backend"]](**{k: v for k, v in cfg.items() if k != "backend"})
            return f"{name}@{ver}", self._cache[(name, ver)], meta

    def promote(self, name: str, version: str, min_macro_acc_delta: float = -0.01) -> None:
        m = self.spec["models"][name]
        cand, cur = m["versions"][version], m["versions"].get(m.get("aliases", {}).get("stable", ""), None)
        if not cand.get("eval") or not cand.get("promoted"):
            raise RegistryError("candidate has no passing eval record (set eval and promoted=true via the lab's regression gate)")
        if cur and cur.get("eval") and cand["eval"]["macro_acc"] - cur["eval"]["macro_acc"] < min_macro_acc_delta:
            raise RegistryError("candidate regresses vs current stable")
        m.setdefault("aliases", {})["stable"] = version
        m["aliases"]["latest"] = version
