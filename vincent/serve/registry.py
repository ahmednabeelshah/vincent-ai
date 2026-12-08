"""Model registry with versioning, aliases and a promotion gate.

models.yaml:
  models:
    vincent-1:
      default: stable            # alias used when the client sends model="vincent-1"
      versions:
        v1: {backend: transformers, path: /dbfs/vincent/v1, base: Qwen/Qwen3-32B, eval: {macro_acc: 0.61}, promoted: true}
      aliases: {stable: v1, latest: v1}
Own weights: {backend: tinylm, path: <checkpoint dir>, manifest_sha256: <sha>} or {backend: transformers, path, manifest_sha256}
(see vincent/training/checkpoint.py); upstream keys come from `api_key_env` (an environment variable name).
Client selects `vincent-1`, `vincent-1@v1`, or `vincent-1@latest`. Backends are built lazily and cached.
`promote()` refuses to move `stable` unless the candidate's recorded eval passed the regression gate vs the current stable.
For any NON-TEST promotion (a version not served by the in-process mock backend) it additionally requires a signed
`PromotionEvidence` record and a human `ApprovalToken` (vincent/improve/promotion.py); the spec's optional
`promotion_policy:` block configures it (`require_evidence: always` also guards mock versions).
Serving options per version: `workers: N` runs generation in N killable subprocesses (workers.py); tinylm
`max_batch: N` (+ `batch_window_ms`) enables dynamic batching. Local weights go through weights.check_weights_dir
(pinned manifest, safetensors only).
Hot reload: `reload(spec)` / `reload_file(path)` / `rollback_reload()` (admin API: POST /admin/registry/reload) -
validate -> lineage promotion check for newly served non-test versions -> build + hash-verify + warm up -> atomic
swap. `acquire()` returns a Lease; retired versions unload (backend.close()) when their last lease is released.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import yaml

from .backends import BackendBase, MockBackend, TinyLMBackend, TransformersBackend, UpstreamBackend


log = logging.getLogger("vincent.serve")
LOCAL_BACKENDS = ("tinylm", "transformers")
_META_ONLY = ("eval", "promoted", "base", "notes", "reasoning", "promotion_evidence_digest", "approved_by", "workers")


class RegistryError(KeyError):
    pass


class ReloadError(RegistryError):
    """A hot reload was refused or failed; the previously served spec is still live."""


class _Entry:
    """A loaded backend plus the number of requests currently using it (unloaded once retired and idle)."""

    def __init__(self, backend: BackendBase, key):
        self.backend, self.key = backend, key
        self.refs = 0
        self.retired = False
        self.unloaded = threading.Event()


def _unload(entry: "_Entry") -> None:
    close = getattr(entry.backend, "close", None)
    if close is not None:
        try:
            close()
        except Exception as e:  # noqa: BLE001
            log.warning("unloading %s failed: %s", entry.key[:2], type(e).__name__)
    entry.unloaded.set()


def _fingerprint(meta: Dict[str, Any]) -> str:
    cfg = {k: v for k, v in meta.items() if k not in _META_ONLY}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


class Lease:
    """A request's hold on one loaded backend version; `release()` (idempotent) lets a retired version unload."""

    def __init__(self, registry: "ModelRegistry", rid: str, entry: Optional[_Entry], backend: BackendBase, meta):
        self.rid, self.backend, self.meta = rid, backend, meta
        self._reg, self._entry, self._done = registry, entry, False

    def release(self) -> None:
        if self._done:
            return
        self._done = True
        if self._entry is not None:
            self._reg._unref(self._entry)


def _tinylm(**kw) -> BackendBase:
    """Vincent's own TinyLM weights; `manifest_sha256` pins the exact checkpoint (verified before loading)."""
    from ..training.checkpoint import load_tinylm
    if not kw.get("manifest_sha256"):
        raise RegistryError("tinylm versions must pin manifest_sha256")
    from .weights import check_weights_dir
    check_weights_dir(kw["path"], kw["manifest_sha256"], "vincent-tinylm")
    model, _ = load_tinylm(Path(kw["path"]), kw["manifest_sha256"])
    if int(kw.get("max_batch", 1)) > 1:
        from .backends import MicroBatchingTinyLMBackend
        return MicroBatchingTinyLMBackend(model, max_new=int(kw.get("max_new", 16)), max_batch=int(kw["max_batch"]),
                                     window_s=float(kw.get("batch_window_ms", 3)) / 1000)
    return TinyLMBackend(model, max_new=int(kw.get("max_new", 16)))


def _transformers(**kw) -> BackendBase:
    """Own HF weights: pinned manifest, safetensors only, local files only, no remote code (vincent/serve/weights.py)."""
    from .weights import check_weights_dir
    check_weights_dir(kw["path"], kw.get("manifest_sha256"), "hf")
    return TransformersBackend(kw["path"], secure=True, **{k: v for k, v in kw.items() if k in ("dtype", "device")})


def build_backend(backend: str, cfg: Dict[str, Any]) -> BackendBase:
    """Build a backend from the default factories (used inside worker subprocesses)."""
    return ModelRegistry().factories[backend](**cfg)


class ModelRegistry:
    def __init__(self, spec: Optional[Dict[str, Any]] = None, factories: Optional[Dict[str, Callable[..., BackendBase]]] = None,
                 test_backends: Tuple[str, ...] = (), lineage=None):
        # test_backends: extra in-process backend names (code-only, never from YAML) treated like `mock` by the promotion gate
        self.test_backends = ("mock", *test_backends)
        self.spec = spec or {"models": {}}
        if lineage is None and self.spec.get("lineage_db"):
            from ..improve.lineage import LineageLedger
            lineage = LineageLedger(self.spec["lineage_db"])
        self.lineage = lineage
        self.factories: Dict[str, Callable[..., BackendBase]] = {
            "mock": lambda **kw: MockBackend(**{k: v for k, v in kw.items() if k == "reply"}),
            "transformers": _transformers,
            "tinylm": _tinylm,
            "upstream": lambda **kw: UpstreamBackend(kw["base_url"], kw["served_model"],
                                                     kw.get("api_key") or os.environ.get(kw.get("api_key_env", ""), "")),
            **(factories or {})}
        self._cache: Dict[Tuple[str, str], BackendBase] = {}      # legacy get() view: (name, ver) -> backend
        self._entries: Dict[Tuple[str, str, str], _Entry] = {}     # (name, ver, config fingerprint) -> entry
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()                         # one backend build at a time
        self._reload_lock = threading.Lock()
        self._prev_spec: Optional[Dict[str, Any]] = None
        self.generation = 0
        self.reload_log: list = []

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
        return self._resolve_in(self.spec, model_id)

    def _resolve_in(self, spec, model_id: str) -> Tuple[str, str]:
        name, _, ver = model_id.partition("@")
        m = spec["models"].get(name)
        if not m:
            raise RegistryError(f"unknown model '{model_id}'")
        ver = ver or m.get("default", "stable")
        ver = m.get("aliases", {}).get(ver, ver)
        if ver not in m["versions"]:
            raise RegistryError(f"unknown version '{ver}' for '{name}'")
        return name, ver

    def describe(self, model_id: str) -> Tuple[str, Dict[str, Any]]:
        """Resolve to `name@version` and its metadata WITHOUT loading the backend."""
        name, ver = self.resolve(model_id)
        return f"{name}@{ver}", self.spec["models"][name]["versions"][ver]

    def _build(self, meta: Dict[str, Any]) -> BackendBase:
        cfg = {k: v for k, v in meta.items() if k not in _META_ONLY and k != "backend"}
        if meta["backend"] not in self.factories:
            raise RegistryError(f"unknown backend '{meta['backend']}'")
        if int(meta.get("workers") or 0) > 0:
            from .workers import ProcessBackend
            if meta["backend"] not in ("mock", "tinylm", "transformers", "upstream"):
                raise RegistryError("process workers support the built-in backends only")
            counter = None
            if meta["backend"] in LOCAL_BACKENDS:      # verify in the parent too: refuse before spawning anything
                from .weights import check_weights_dir
                check_weights_dir(cfg["path"], cfg.get("manifest_sha256"),
                                  "vincent-tinylm" if meta["backend"] == "tinylm" else "hf")
            if meta["backend"] == "tinylm":
                counter = TinyLMBackend.count_tokens.__get__(TinyLMBackend.__new__(TinyLMBackend))
            elif meta["backend"] == "transformers":
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
                counter = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
            return ProcessBackend("vincent.serve.registry:build_backend", (meta["backend"], cfg),
                                  workers=int(meta["workers"]), name=meta["backend"], counter=counter)
        return self.factories[meta["backend"]](**cfg)

    def _entry(self, spec, name: str, ver: str) -> _Entry:
        meta = spec["models"][name]["versions"][ver]
        key = (name, ver, _fingerprint(meta))
        with self._lock:
            e = self._entries.get(key)
            injected = self._cache.get((name, ver))          # backend placed directly in the legacy cache
            if injected is not None and (e is None or e.backend is not injected):
                if e is not None:
                    self._retire([key])
                e = self._entries[key] = _Entry(injected, key)
            if e is not None and not e.retired:
                return e
        with self._load_lock:
            with self._lock:
                e = self._entries.get(key)
                if e is not None and not e.retired:
                    return e
            backend = self._build(meta)                  # failed loads raise and are never cached
            with self._lock:
                e = self._entries[key] = _Entry(backend, key)
                self._cache[(name, ver)] = backend
                return e

    def get(self, model_id: str) -> Tuple[str, BackendBase, Dict[str, Any]]:
        """Load (once) and return the backend. A failed load (e.g. manifest hash mismatch) raises and is not cached."""
        spec = self.spec
        name, ver = self.resolve(model_id)
        e = self._entry(spec, name, ver)
        return f"{name}@{ver}", e.backend, spec["models"][name]["versions"][ver]

    def acquire(self, model_id: str) -> Lease:
        """Like get(), but holds a reference: a hot reload never unloads a version while a lease on it is open, so
        in-flight requests finish on the version they started on."""
        if type(self).get is not ModelRegistry.get:          # subclasses with their own routing (hot-swap/canary)
            rid, backend, meta = self.get(model_id)
            return Lease(self, rid, None, backend, meta)
        for _ in range(8):
            spec = self.spec
            name, ver = self._resolve_in(spec, model_id)
            e = self._entry(spec, name, ver)
            with self._lock:
                if not e.retired:                        # retired between lookup and ref: retry on the new spec
                    e.refs += 1
                    return Lease(self, f"{name}@{ver}", e, e.backend, spec["models"][name]["versions"][ver])
        raise RegistryError("model is being reloaded; retry")

    def _unref(self, e: _Entry) -> None:
        with self._lock:
            e.refs -= 1
            idle = e.retired and e.refs == 0 and not e.unloaded.is_set()
        if idle:
            _unload(e)

    def _retire(self, keys) -> list:
        """Mark entries retired (caller holds the lock); returns the idle ones to unload outside the lock."""
        idle = []
        for k in keys:
            e = self._entries.pop(k, None)
            if e is None:
                continue
            e.retired = True
            if self._cache.get(k[:2]) is e.backend:
                self._cache.pop(k[:2], None)
            if e.refs == 0:
                idle.append(e)
        return idle

    def loaded(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {f"{k[0]}@{k[1]}": {"refs": e.refs, "fingerprint": k[2][:12]} for k, e in self._entries.items()}

    # ------------------------------------------------------------------------------------------- hot reload
    def validate_spec(self, spec: Any) -> None:
        if not isinstance(spec, dict) or not isinstance(spec.get("models"), dict) or not spec["models"]:
            raise ReloadError("spec needs a non-empty 'models' mapping")
        for name, m in spec["models"].items():
            if not isinstance(name, str) or not name or "@" in name or not isinstance(m, dict):
                raise ReloadError(f"invalid model entry {name!r}")
            vers = m.get("versions")
            if not isinstance(vers, dict) or not vers:
                raise ReloadError(f"{name}: needs versions")
            for v, meta in vers.items():
                if not isinstance(meta, dict) or meta.get("backend") not in self.factories:
                    raise ReloadError(f"{name}@{v}: unknown backend")
                if meta["backend"] in LOCAL_BACKENDS and not meta.get("manifest_sha256"):
                    raise ReloadError(f"{name}@{v}: local weights must pin manifest_sha256")
                w = meta.get("workers", 0)
                if not isinstance(w, int) or not 0 <= w <= 64:
                    raise ReloadError(f"{name}@{v}: workers must be an int in [0, 64]")
            aliases = m.get("aliases", {}) or {}
            if not isinstance(aliases, dict) or any(t not in vers for t in aliases.values()):
                raise ReloadError(f"{name}: alias points at an unknown version")
            d = m.get("default", "stable")
            if aliases.get(d, d) not in vers:
                raise ReloadError(f"{name}: default '{d}' does not resolve")

    def _served(self, spec) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Versions reachable through a model's default or aliases (warm-loaded on reload)."""
        out = {}
        for name, m in spec["models"].items():
            al = m.get("aliases", {}) or {}
            d = m.get("default", "stable")
            for target in {al.get(d, d), *al.values()}:
                out[(name, target)] = m["versions"][target]
        return out

    def _check_promoted(self, spec, lineage) -> None:
        """Every non-test version that becomes servable - newly aliased, or added / changed (even if only reachable
        as name@version) - must be a lineage-recorded, promoted candidate with the same manifest."""
        old_served = self._served(self.spec) if self.spec.get("models") else {}
        old_all = {(n, v): m for n, mm in self.spec.get("models", {}).items() for v, m in mm["versions"].items()}
        served = self._served(spec)
        for name, mm in spec["models"].items():
            for ver, meta in mm["versions"].items():
                if meta["backend"] in self.test_backends:
                    continue
                fp = _fingerprint(meta)
                was = old_served if (name, ver) in served else old_all
                prev = was.get((name, ver))
                if prev is not None and _fingerprint(prev) == fp:
                    continue                               # unchanged, and not newly exposed through an alias
                self._check_one(lineage, name, ver, meta)

    def _check_one(self, lineage, name, ver, meta) -> None:
        from ..improve.lineage import LineageError
        if lineage is None:
            raise ReloadError(f"{name}@{ver}: serving a non-test version requires a lineage ledger")
        try:
            rec = lineage.candidate(name, ver)
            promoted = ver in lineage.promoted_versions(name)
        except LineageError as e:
            raise ReloadError(f"{name}@{ver}: {e}") from None
        if rec is None or not promoted:
            raise ReloadError(f"{name}@{ver}: no lineage promotion record")
        if meta.get("manifest_sha256") != rec["manifest_sha256"] and meta["backend"] in LOCAL_BACKENDS:
            raise ReloadError(f"{name}@{ver}: manifest pin differs from lineage record")

    def reload(self, spec: Dict[str, Any], actor: str = "", warmup: bool = True, _trusted: bool = False) -> Dict[str, Any]:
        """Atomically replace the served spec. Order: validate -> lineage promotion check -> build (checkpoint hash
        verified by the factories) + warm-up of every served version -> one pointer swap. Any failure discards the
        new backends and leaves the old spec serving. Versions that disappear or change are retired: requests
        already holding a lease finish on them; they unload when the last lease is released."""
        spec = copy.deepcopy(spec)
        self.validate_spec(spec)
        if spec.get("lineage_db") != self.spec.get("lineage_db"):
            raise ReloadError("lineage_db cannot be changed by a hot reload")
        if spec.get("promotion_policy") != self.spec.get("promotion_policy"):
            raise ReloadError("promotion_policy cannot be changed by a hot reload")
        with self._reload_lock:
            if not _trusted:
                self._check_promoted(spec, self.lineage)
            built: list = []
            try:
                for (name, ver), meta in self._served(spec).items():
                    key = (name, ver, _fingerprint(meta))
                    with self._lock:
                        have = key in self._entries and not self._entries[key].retired
                    if have:
                        continue
                    with self._load_lock:
                        b = self._build(meta)
                    built.append((key, _Entry(b, key)))
                    if warmup:
                        b.generate([{"role": "user", "content": "ping"}], max_tokens=1, temperature=0.0)
            except Exception as e:
                for _, ent in built:
                    _unload(ent)
                log.error("registry reload failed (%s); previous spec kept", type(e).__name__)
                self.reload_log.append({"ok": False, "actor": actor, "error": type(e).__name__,
                                        "generation": self.generation})
                if isinstance(e, ReloadError):
                    raise
                raise ReloadError(f"reload failed while loading new versions: {type(e).__name__}") from None
            with self._lock:
                keep = {(n, v, _fingerprint(m)) for n, mm in spec["models"].items() for v, m in mm["versions"].items()}
                for key, ent in built:
                    self._entries[key] = ent
                    self._cache[key[:2]] = ent.backend
                idle = self._retire([k for k in list(self._entries) if k not in keep])
                self._prev_spec, self.spec = self.spec, spec
                self._policy = None
                self.generation += 1
                gen = self.generation
        for e in idle:
            _unload(e)
        row = {"ok": True, "actor": actor, "generation": gen, "loaded": sorted(f"{k[0]}@{k[1]}" for k, _ in built)}
        self.reload_log.append(row)
        log.info("registry reloaded to generation %d", gen)
        return row

    def reload_file(self, path, actor: str = "") -> Dict[str, Any]:
        try:
            spec = yaml.safe_load(Path(path).read_text())
        except (OSError, yaml.YAMLError) as e:
            raise ReloadError(f"cannot read models file: {type(e).__name__}") from None
        return self.reload(spec, actor)

    def rollback_reload(self, actor: str = "") -> Dict[str, Any]:
        """Return to the spec that was live before the last successful reload (it was validated when it went live)."""
        if self._prev_spec is None:
            raise ReloadError("no previous spec to roll back to")
        return self.reload(self._prev_spec, actor, _trusted=True)

    @property
    def promotion_policy(self):
        from ..improve.promotion import PromotionPolicy
        if getattr(self, "_policy", None) is None:
            self._policy = PromotionPolicy.from_spec(self.spec.get("promotion_policy"))
        return self._policy

    def requires_evidence(self, name: str, version: str) -> bool:
        from ..improve.promotion import is_test_promotion
        m = self.spec["models"][name]
        mode = self.promotion_policy.require_evidence
        if mode == "always":
            return True
        test = is_test_promotion([m["versions"][version], m["versions"].get(m.get("aliases", {}).get("stable", ""))], self.test_backends)
        if mode == "never" and not test:
            raise RegistryError("promotion_policy.require_evidence=never is only allowed for mock (test) versions")
        return not test

    def check_evidence(self, name: str, version: str, evidence=None, approval=None, consume: bool = False) -> None:
        """Fail-closed evidence + approval check (no-op for test promotions). consume=True marks the approval nonce used."""
        from ..improve import promotion as P
        if not self.requires_evidence(name, version):
            return
        m = self.spec["models"][name]
        stable = m.get("aliases", {}).get("stable")
        if evidence is None:
            raise RegistryError("non-test promotion requires signed PromotionEvidence")
        if isinstance(evidence, dict):
            evidence = P.PromotionEvidence.from_json(evidence)
        try:
            P.verify_evidence(evidence, f"{name}@{version}", f"{name}@{stable}" if stable else None, self.promotion_policy, m["versions"][version])
            P.verify_approval(approval, evidence, self.promotion_policy)
        except P.PromotionError as e:
            raise RegistryError(f"promotion refused: {e}") from None
        if consume:
            try:
                self.promotion_policy.consume(approval)     # atomic, persistent single use (fail-closed without ledger)
            except P.PromotionError as e:
                raise RegistryError(f"promotion refused: {e}") from None
            m["versions"][version]["promotion_evidence_digest"] = evidence.digest()
            m["versions"][version]["approved_by"] = approval.approver

    def requires_lineage(self, name: str, version: str) -> bool:
        """Lineage is mandatory when a ledger is attached and for every non-test promotion (fail-closed)."""
        return self.lineage is not None or self.requires_evidence(name, version)

    def _check_lineage(self, name: str, version: str, evidence=None):
        from ..improve.lineage import LineageError
        if not self.requires_lineage(name, version):
            return None
        if self.lineage is None:
            raise RegistryError("promotion refused: non-test promotion requires a lineage ledger")
        try:
            rec = self.lineage.candidate(name, version)
        except LineageError as e:
            raise RegistryError(f"promotion refused: {e}") from None
        if rec is None:
            raise RegistryError(f"promotion refused: {name}@{version} has no lineage record")
        meta = self.spec["models"][name]["versions"][version]
        if meta.get("manifest_sha256") and meta["manifest_sha256"] != rec["manifest_sha256"]:
            raise RegistryError("promotion refused: registry manifest pin differs from lineage record")
        if evidence is not None:
            digest = evidence.digest() if hasattr(evidence, "digest") else None
            if digest is None:
                from ..improve.promotion import PromotionEvidence
                digest = PromotionEvidence.from_json(evidence).digest()
            if digest != rec["evidence_sha256"]:
                raise RegistryError("promotion refused: evidence digest differs from lineage record")
        return rec

    def promote(self, name: str, version: str, min_macro_acc_delta: float = -0.01, evidence=None, approval=None) -> None:
        from ..improve.lineage import LineageError, assert_executed_scores
        m = self.spec["models"][name]
        cand, cur = m["versions"][version], m["versions"].get(m.get("aliases", {}).get("stable", ""), None)
        try:
            assert_executed_scores(cand.get("eval"), evidence.to_json() if hasattr(evidence, "to_json") else evidence)
        except LineageError as e:
            raise RegistryError(f"promotion refused: {e}") from None
        self.check_evidence(name, version, evidence, approval, consume=False)
        rec = self._check_lineage(name, version, evidence)
        if not cand.get("eval") or not cand.get("promoted"):
            raise RegistryError("candidate has no passing eval record (set eval and promoted=true via the lab's regression gate)")
        if cur and cur.get("eval") and cand["eval"]["macro_acc"] - cur["eval"]["macro_acc"] < min_macro_acc_delta:
            raise RegistryError("candidate regresses vs current stable")
        self.check_evidence(name, version, evidence, approval, consume=True)
        if rec is not None:
            self.lineage.append("promote", name, version, manifest_sha256=rec["manifest_sha256"],
                                parent_sha256=rec["parent_sha256"], data_sha256=rec["data_sha256"],
                                config_sha256=rec["config_sha256"], evidence_sha256=rec["evidence_sha256"],
                                approval_id=approval.token_id() if approval is not None else "",
                                actor=getattr(approval, "approver", "") or "")
        m.setdefault("aliases", {})["stable"] = version
        m["aliases"]["latest"] = version

    def rollback(self, name: str, version: str, actor: str = "") -> Dict[str, Any]:
        """Point ``stable`` back at an EARLIER PROMOTED version, re-verifying its checkpoint against the lineage hash."""
        from ..improve.lineage import LineageError
        if self.lineage is None:
            raise RegistryError("rollback requires a lineage ledger")
        try:
            if version not in self.lineage.promoted_versions(name):
                raise RegistryError(f"rollback refused: {name}@{version} was never promoted")
            rec = self.lineage.candidate(name, version)
        except LineageError as e:
            raise RegistryError(f"rollback refused: {e}") from None
        meta = self.spec["models"][name]["versions"][version]
        if meta.get("manifest_sha256") and meta["manifest_sha256"] != rec["manifest_sha256"]:
            raise RegistryError("rollback refused: registry manifest pin differs from lineage record")
        if meta.get("path") and meta.get("backend") in ("tinylm", "transformers"):
            from ..training.checkpoint import CheckpointError, verify
            try:
                verify(Path(meta["path"]), rec["manifest_sha256"])
            except CheckpointError as e:
                raise RegistryError(f"rollback refused: {e}") from None
        row = self.lineage.append("rollback", name, version, manifest_sha256=rec["manifest_sha256"],
                                  parent_sha256=rec["parent_sha256"], data_sha256=rec["data_sha256"],
                                  config_sha256=rec["config_sha256"], evidence_sha256=rec["evidence_sha256"],
                                  actor=actor)
        m = self.spec["models"][name]
        m.setdefault("aliases", {})["stable"] = version
        m["aliases"]["latest"] = version
        with self._lock:
            idle = self._retire([k for k in list(self._entries) if k[:2] == (name, version)])
        for e in idle:                                    # reload from the re-verified checkpoint
            _unload(e)
        return row
