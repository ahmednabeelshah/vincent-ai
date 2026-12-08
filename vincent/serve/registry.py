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
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import yaml

from .backends import BackendBase, MockBackend, TinyLMBackend, TransformersBackend, UpstreamBackend


class RegistryError(KeyError):
    pass


def _tinylm(**kw) -> BackendBase:
    """Vincent's own TinyLM weights; `manifest_sha256` pins the exact checkpoint (verified before loading)."""
    from ..training.checkpoint import load_tinylm
    if not kw.get("manifest_sha256"):
        raise RegistryError("tinylm versions must pin manifest_sha256")
    model, _ = load_tinylm(Path(kw["path"]), kw["manifest_sha256"])
    return TinyLMBackend(model, max_new=int(kw.get("max_new", 16)))


def _transformers(**kw) -> BackendBase:
    """HF weights; with `manifest_sha256` every file is re-hashed against the pinned manifest before loading."""
    if kw.get("manifest_sha256"):
        from ..training.checkpoint import verify
        verify(Path(kw["path"]), kw["manifest_sha256"], "hf")
    return TransformersBackend(kw["path"], **{k: v for k, v in kw.items() if k in ("dtype", "device")})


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

    def describe(self, model_id: str) -> Tuple[str, Dict[str, Any]]:
        """Resolve to `name@version` and its metadata WITHOUT loading the backend."""
        name, ver = self.resolve(model_id)
        return f"{name}@{ver}", self.spec["models"][name]["versions"][ver]

    def get(self, model_id: str) -> Tuple[str, BackendBase, Dict[str, Any]]:
        """Load (once) and return the backend. A failed load (e.g. manifest hash mismatch) raises and is not cached."""
        name, ver = self.resolve(model_id)
        meta = self.spec["models"][name]["versions"][ver]
        with self._lock:
            if (name, ver) not in self._cache:
                cfg = {k: v for k, v in meta.items() if k not in ("eval", "promoted", "base", "notes", "reasoning",
                                                                   "promotion_evidence_digest", "approved_by")}
                self._cache[(name, ver)] = self.factories[meta["backend"]](**{k: v for k, v in cfg.items() if k != "backend"})
            return f"{name}@{ver}", self._cache[(name, ver)], meta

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
            self._cache.pop((name, version), None)        # reload from the re-verified checkpoint
        return row
