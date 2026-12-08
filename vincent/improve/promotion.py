"""Controlled promotion: signed evidence + operator approval, checked by ``ModelRegistry.promote``.

Two separate secrets, two separate roles:
  * ``VINCENT_PROMOTION_SIGNING_KEY`` - held by the evaluation pipeline. ``sign_evidence`` HMAC-SHA256-signs a canonical
    ``PromotionEvidence`` record. The signature proves the record was produced by a holder of that key and not edited.
  * ``VINCENT_PROMOTION_APPROVAL_KEY`` - held by a HUMAN operator only. An ``ApprovalToken`` binds the operator's name,
    an expiry and a nonce to one evidence digest. No code path in Vincent mints approval tokens automatically: the
    agent, the improvement engine and the rollout controller only VERIFY them. ``scripts/approve_promotion.py`` is the
    operator CLI (requires an explicit confirmation flag and the approval key in the operator's own environment).

``verify_promotion`` is fail-closed and RECOMPUTES what it can instead of trusting fields: the evidence digest, the
seed-level gate from per-seed scores (``crossseed.seed_level_gate``), the holdout-leak proof from the hash lists, and the
freshness against the CURRENT stable version (stale evidence for an old base is refused).

Approval tokens are single-use ACROSS PROCESSES AND RESTARTS: consumption is an insert-unique into a SQLite ledger
(``VINCENT_PROMOTION_LEDGER``, or ``PromotionPolicy.ledger_path`` set in code) inside one transaction, so a replayed
token, or two processes racing the same token, cannot both promote. A non-test promotion with no ledger configured is
refused (fail-closed). ``PromotionPolicy.memory_ledger=True`` (code only, never from YAML) is a per-process in-memory
fallback intended for unit tests.

Test promotions (every version involved uses the in-process ``mock`` backend) are exempt unless the registry's
``promotion_policy.require_evidence`` is ``always``.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from ..sqlite_wal import connect_wal

from .crossseed import canonical, seed_level_gate, sha256_json

SIGNING_ENV, APPROVAL_ENV = "VINCENT_PROMOTION_SIGNING_KEY", "VINCENT_PROMOTION_APPROVAL_KEY"
LEDGER_ENV = "VINCENT_PROMOTION_LEDGER"
SCHEMA = "vincent.promotion_evidence/v1"


class PromotionError(PermissionError):
    pass


def holdout_leak_proof(train_hashes: Sequence[str], holdout_hashes: Sequence[str]) -> Dict[str, Any]:
    """Proof object: digests of the sorted unique hash sets and their overlap. Recomputed by the verifier."""
    tr, ho = sorted(set(train_hashes)), sorted(set(holdout_hashes))
    return {"train_digest": sha256_json(tr), "holdout_digest": sha256_json(ho), "n_train": len(tr), "n_holdout": len(ho),
            "overlap": len(set(tr) & set(ho)), "train_hashes": tr, "holdout_hashes": ho}


@dataclass
class PromotionEvidence:
    candidate: str                               # "name@version"
    base: str                                    # "name@version" of the stable version at evaluation time
    data_manifest_sha256: Dict[str, str]         # e.g. {"train": ..., "holdout": ..., "gate": ...}
    contract_digest: str                         # digest of the verifier contracts used
    suite_digest: str                            # digest of the evaluation suite (benchmarks + prompts + metric)
    prereg_digest: str                           # crossseed.Hypothesis.digest() of the pre-registered gate
    per_seed: Dict[str, Dict[str, float]]        # {"base": {seed: score}, "candidate": {seed: score}}
    gate: Dict[str, Any]                         # {"min_effect":..,"alpha":..,"min_seeds":..,"max_regression":..}
    gate_verdicts: Dict[str, bool]               # named checks, all must be True
    verifier_pass_rate: float                    # fraction of candidate training data passing execution verifiers
    leak_proof: Dict[str, Any]                   # holdout_leak_proof(...)
    ci: List[float] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    schema: str = SCHEMA
    signature: str = ""

    def body(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("signature")
        return d

    def digest(self) -> str:
        return sha256_json(self.body())

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "PromotionEvidence":
        return cls(**d)


def _key(explicit: Optional[bytes], env: str) -> bytes:
    k = explicit if explicit is not None else os.environ.get(env, "").encode()
    if len(k) < 16:
        raise PromotionError(f"{env} is not configured (>=16 bytes required); promotion is fail-closed")
    return k


def _mac(key: bytes, msg: str) -> str:
    return hmac.new(key, msg.encode(), hashlib.sha256).hexdigest()


def sign_evidence(ev: PromotionEvidence, key: Optional[bytes] = None) -> PromotionEvidence:
    ev.signature = _mac(_key(key, SIGNING_ENV), ev.digest())
    return ev


@dataclass
class ApprovalToken:
    evidence_digest: str
    approver: str
    expires_at: float
    nonce: str
    mac: str = ""

    def message(self) -> str:
        return canonical({"evidence_digest": self.evidence_digest, "approver": self.approver, "expires_at": self.expires_at, "nonce": self.nonce})

    def token_id(self) -> str:
        """Stable identity of a token. Keyed on the nonce alone so re-signing a different message with a reused nonce
        is also refused."""
        return hashlib.sha256(("vincent.approval/" + self.nonce).encode()).hexdigest()


class ApprovalLedger:
    """Persistent single-use record of consumed approval tokens (SQLite, WAL, insert-unique in one transaction)."""

    def __init__(self, path: str, busy_timeout_s: float = 30.0):
        self.path, self.busy_timeout_s = str(path), busy_timeout_s
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS used_approvals (token_id TEXT PRIMARY KEY, evidence_digest TEXT NOT NULL,"
                       " approver TEXT NOT NULL, used_at REAL NOT NULL)")

    def _connect(self) -> sqlite3.Connection:
        try:
            return connect_wal(self.path, self.busy_timeout_s)
        except sqlite3.Error as e:
            raise PromotionError(f"approval ledger unavailable ({type(e).__name__}); promotion is fail-closed") from None

    def is_used(self, tok: ApprovalToken) -> bool:
        db = self._connect()
        try:
            return db.execute("SELECT 1 FROM used_approvals WHERE token_id=?", (tok.token_id(),)).fetchone() is not None
        finally:
            db.close()

    def consume(self, tok: ApprovalToken) -> None:
        """Atomically mark `tok` used; raises PromotionError if any process already consumed it."""
        db = self._connect()
        try:
            db.execute("CREATE TABLE IF NOT EXISTS used_approvals (token_id TEXT PRIMARY KEY, evidence_digest TEXT NOT NULL,"
                       " approver TEXT NOT NULL, used_at REAL NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("INSERT INTO used_approvals (token_id, evidence_digest, approver, used_at) VALUES (?, ?, ?, ?)",
                           (tok.token_id(), tok.evidence_digest, tok.approver, time.time()))
            except sqlite3.IntegrityError:
                db.execute("ROLLBACK")
                raise PromotionError("approval token already used") from None
            db.execute("COMMIT")
        except sqlite3.Error as e:
            raise PromotionError(f"approval ledger unavailable ({type(e).__name__}); promotion is fail-closed") from None
        finally:
            db.close()


def mint_approval_token(evidence_digest: str, approver: str, key: bytes, ttl_s: float = 3600.0, nonce: Optional[str] = None) -> ApprovalToken:
    """OPERATOR USE ONLY (scripts/approve_promotion.py). Requires the approval key passed explicitly; never read from the
    environment here so that no automated caller can mint a token by accident."""
    if not approver.strip():
        raise PromotionError("approver name required")
    t = ApprovalToken(evidence_digest, approver.strip(), time.time() + ttl_s, nonce or os.urandom(12).hex())
    t.mac = _mac(_key(key, APPROVAL_ENV), t.message())
    return t


@dataclass
class PromotionPolicy:
    require_evidence: str = "non_test"           # non_test | always | never (never only allowed for mock backends)
    max_age_s: float = 7 * 86400.0
    min_verifier_pass_rate: float = 0.95
    min_seeds: int = 5
    expected_contract_digest: Optional[str] = None
    expected_suite_digest: Optional[str] = None
    required_verdicts: Sequence[str] = ("seed_level_gate", "no_regression", "verifier", "no_holdout_leak")
    signing_key: Optional[bytes] = None          # None -> environment
    approval_key: Optional[bytes] = None         # None -> environment
    used_nonces: Set[str] = field(default_factory=set)
    ledger_path: Optional[str] = None            # None -> VINCENT_PROMOTION_LEDGER; never from YAML
    memory_ledger: bool = False                  # in-process only (unit tests); never from YAML

    def ledger(self) -> Optional[ApprovalLedger]:
        path = self.ledger_path or os.environ.get(LEDGER_ENV, "").strip()
        if not path:
            return None
        try:
            return ApprovalLedger(path)
        except sqlite3.Error as e:
            raise PromotionError(f"approval ledger unavailable ({type(e).__name__}); promotion is fail-closed") from None

    def _ledger_or_fail(self) -> Optional[ApprovalLedger]:
        ledger = self.ledger()
        if ledger is None and not self.memory_ledger:
            raise PromotionError(f"{LEDGER_ENV} is not configured; single-use approval cannot be enforced "
                                 "across processes, promotion is fail-closed")
        return ledger

    def consume(self, tok: ApprovalToken) -> None:
        """Mark `tok` used (persistently when a ledger is configured). Raises PromotionError on replay."""
        ledger = self._ledger_or_fail()
        if tok.nonce in self.used_nonces:
            raise PromotionError("approval token already used")
        if ledger is not None:
            ledger.consume(tok)
        self.used_nonces.add(tok.nonce)

    @classmethod
    def from_spec(cls, d: Optional[Dict[str, Any]]) -> "PromotionPolicy":
        d = dict(d or {})
        for k in ("signing_key", "approval_key", "used_nonces", "ledger_path", "memory_ledger"):     # never from YAML
            d.pop(k, None)
        return cls(**d)


def verify_evidence(ev: PromotionEvidence, candidate: str, base: Optional[str], policy: PromotionPolicy,
                    candidate_meta: Optional[Dict[str, Any]] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """Raise PromotionError on any defect; returns the recomputed gate on success."""
    now = time.time() if now is None else now
    if ev.schema != SCHEMA:
        raise PromotionError(f"unknown evidence schema {ev.schema!r}")
    from .lineage import LineageError, assert_executed_scores
    try:
        assert_executed_scores(ev.body(), (candidate_meta or {}).get("eval"))
    except LineageError as e:
        raise PromotionError(str(e)) from None
    if not ev.signature or not hmac.compare_digest(ev.signature, _mac(_key(policy.signing_key, SIGNING_ENV), ev.digest())):
        raise PromotionError("evidence signature invalid (forged or modified)")
    if ev.candidate != candidate:
        raise PromotionError(f"evidence is for {ev.candidate}, not {candidate}")
    if (base or "") != (ev.base or ""):
        raise PromotionError(f"stale evidence: evaluated against {ev.base}, current stable is {base}")
    if now - ev.created_at > policy.max_age_s or ev.created_at > now + 300:
        raise PromotionError("stale evidence: older than policy.max_age_s (or dated in the future)")
    meta = candidate_meta or {}
    for k_meta, k_ev in (("data_manifest_sha256", "data_manifest_sha256"),):
        if meta.get(k_meta) is not None and meta[k_meta] != getattr(ev, k_ev):
            raise PromotionError("data manifest mismatch between registry entry and evidence")
    for want, got, label in ((policy.expected_contract_digest or meta.get("contract_digest"), ev.contract_digest, "contract"),
                             (policy.expected_suite_digest or meta.get("suite_digest"), ev.suite_digest, "suite")):
        if not got or (want and want != got):
            raise PromotionError(f"{label} digest mismatch or missing")
    if not ev.prereg_digest:
        raise PromotionError("no pre-registration digest")
    missing = [v for v in policy.required_verdicts if ev.gate_verdicts.get(v) is not True]
    if missing:
        raise PromotionError(f"gate verdicts not passed: {missing}")
    if not (0.0 <= ev.verifier_pass_rate <= 1.0) or ev.verifier_pass_rate < policy.min_verifier_pass_rate:
        raise PromotionError(f"verifier pass rate {ev.verifier_pass_rate} < {policy.min_verifier_pass_rate}")
    lp = ev.leak_proof or {}
    re = holdout_leak_proof(lp.get("train_hashes", []), lp.get("holdout_hashes", []))
    if re["n_holdout"] == 0 or re["overlap"] != 0 or re["train_digest"] != lp.get("train_digest") or re["holdout_digest"] != lp.get("holdout_digest"):
        raise PromotionError("holdout-leak proof failed (overlap, empty holdout or digest mismatch)")
    if ev.data_manifest_sha256.get("holdout") not in (None, re["holdout_digest"]):
        raise PromotionError("holdout manifest digest does not match leak proof")
    try:
        base_s = {int(k): float(v) for k, v in ev.per_seed["base"].items()}
        cand_s = {int(k): float(v) for k, v in ev.per_seed["candidate"].items()}
    except (KeyError, TypeError, ValueError) as e:
        raise PromotionError(f"malformed per-seed scores: {e}") from None
    g = ev.gate or {}
    gate = seed_level_gate(base_s, cand_s, float(g.get("min_effect", 0.0)), float(g.get("alpha", 0.05)),
                           max(policy.min_seeds, int(g.get("min_seeds", 0))), g.get("max_regression"))
    if not gate["pass"]:
        raise PromotionError(f"recomputed seed-level gate fails: {gate.get('reason')}")
    if ev.ci and (abs(ev.ci[0] - gate["ci"][0]) > 0.05 or abs(ev.ci[1] - gate["ci"][1]) > 0.05):
        raise PromotionError("reported CI inconsistent with per-seed scores")
    return gate


def verify_approval(tok: Optional[ApprovalToken], ev: PromotionEvidence, policy: PromotionPolicy, now: Optional[float] = None) -> None:
    now = time.time() if now is None else now
    if tok is None:
        raise PromotionError("human approval token required for non-test promotion")
    if tok.evidence_digest != ev.digest():
        raise PromotionError("approval token is for different evidence")
    if not tok.mac or not hmac.compare_digest(tok.mac, _mac(_key(policy.approval_key, APPROVAL_ENV), tok.message())):
        raise PromotionError("approval token signature invalid")
    if now > tok.expires_at:
        raise PromotionError("approval token expired")
    ledger = policy._ledger_or_fail()
    if tok.nonce in policy.used_nonces or (ledger is not None and ledger.is_used(tok)):
        raise PromotionError("approval token already used")
    if policy.approval_key is None and policy.signing_key is None and os.environ.get(APPROVAL_ENV) == os.environ.get(SIGNING_ENV):
        raise PromotionError("approval key must differ from the evidence signing key")
    if policy.approval_key is not None and policy.approval_key == policy.signing_key:
        raise PromotionError("approval key must differ from the evidence signing key")


def is_test_promotion(versions: Sequence[Optional[Dict[str, Any]]], test_backends: Sequence[str] = ("mock",)) -> bool:
    return all(v.get("backend") in test_backends for v in versions if v is not None)
