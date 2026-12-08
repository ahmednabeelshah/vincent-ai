"""Cross-seed runner + controlled promotion (signed evidence, human approval, canary integration)."""
import json
import random
import time
from dataclasses import replace

import pytest

from vincent.improve import crossseed as X
from vincent.improve import promotion as P
from vincent.security.signing import SigningKey
from vincent.serve.backends import MockBackend
from vincent.serve.infra.hotswap import SLO, ManagedRegistry, RolloutController
from vincent.serve.registry import ModelRegistry, RegistryError

# Deterministic TEST keys (subprocess tests in test_persistent_ledgers re-import them).
SIGN, APPROVE = SigningKey("evidence", b"\x01" * 32), SigningKey("approval", b"\x02" * 32)


# ------------------------------------------------------------------ cross-seed runner
def _trial(cfg, seed):
    r = random.Random(seed * 1000 + int(cfg.get("salt", 0)))
    if cfg.get("boom") and seed == 2:
        raise RuntimeError("boom")
    return {"acc": cfg["mu"] + r.gauss(0, 0.01), "loss": 1 - cfg["mu"]}


def _h(name, mu_t, **kw):
    return X.Hypothesis(name, "t > b", "acc", {"mu": 0.5}, {"mu": mu_t, "salt": 7}, **kw)


def test_supported_effect_reproduces_and_null_is_rejected_with_holm():
    out = X.run_family([_h("real", 0.6, min_effect=0.02), _h("null", 0.5)], _trial)
    r = out["results"]
    assert r["real"]["status"] == "supported" and r["real"]["final"] == "reproduced"
    assert r["real"]["reproduction"]["n_base"] == 5 and r["real"]["p_holm"] >= r["real"]["p"]
    assert r["null"]["final"] == "not_supported"
    assert out["preregistration"]["real"]["digest"] == _h("real", 0.6, min_effect=0.02).digest()


def test_irreproducible_when_new_seeds_disagree():
    def lucky(cfg, seed):          # effect only on discovery seeds
        return {"acc": cfg["mu"] + (0.1 if seed < 100 and cfg.get("salt") else 0) + random.Random(seed).gauss(0, 0.01)}
    r = X.run_family([_h("lucky", 0.5)], lucky)["results"]["lucky"]
    assert r["status"] == "supported" and r["final"] == "irreproducible"


def test_failed_trials_are_not_imputed_and_make_result_inconclusive():
    h = X.Hypothesis("f", "", "acc", {"mu": 0.5}, {"mu": 0.7, "boom": True})
    r = X.run_family([h], _trial)["results"]["f"]
    assert r["status"] == "inconclusive" and any(t["status"] == "error" for t in r["failed_trials"])
    assert len(r["treatment_values"]) == 4


def test_bounded_executor_budget_timeout_and_invalid_metric():
    ex = X.BoundedExecutor(max_trials=3, trial_timeout_s=0.2)
    trials = [X.Trial("h", "baseline", s) for s in range(5)]

    def fn(cfg, seed):
        if seed == 1:
            time.sleep(0.5)
        return {"acc": float("nan")} if seed == 2 else {"acc": 1.0}
    ex.run(fn, trials, {"baseline": {}}, "acc")
    assert [t.status for t in trials] == ["ok", "timeout", "invalid", "skipped_budget", "skipped_budget"]


def test_preregistration_blocks_metric_switch_and_seed_overlap():
    with pytest.raises(ValueError):
        X.Hypothesis("x", "", "acc", {}, {}, seeds=(0, 1, 2, 3, 4), repro_seeds=(4, 5, 6, 7, 8))
    h = _h("m", 0.6)
    trials = {"m": X.BoundedExecutor().run(_trial, X._trials(h, h.seeds), {"baseline": h.baseline, "treatment": h.treatment}, "acc")}
    with pytest.raises(ValueError, match="pre-registered"):
        X.analyze([h], trials, metric_overrides={"m": "loss"})


def test_seed_level_gate_uses_seeds_not_items():
    base = {s: 0.50 + 0.03 * (s % 2) for s in range(5)}
    cand = {s: v + 0.005 for s, v in base.items()}         # tiny, noisy-looking gain on 5 seeds
    g = X.seed_level_gate(base, cand, min_effect=0.02)
    assert not g["pass"] and g["n_base"] == 5
    assert not X.seed_level_gate({0: 1, 1: 1}, {0: 2, 1: 2})["pass"]                    # too few seeds
    assert not X.seed_level_gate({s: 0.5 for s in range(5)}, {s + 1: 0.9 for s in range(5)})["pass"]   # seed mismatch
    assert X.seed_level_gate(base, {s: v + 0.1 for s, v in base.items()}, min_effect=0.02)["pass"]


# ------------------------------------------------------------------ promotion evidence
def _evidence(cand="m@v2", base="m@v1", **over):
    tr, ho = [f"t{i}" for i in range(20)], [f"h{i}" for i in range(5)]
    leak = P.holdout_leak_proof(tr, ho)
    b = {str(s): 0.50 + 0.01 * s for s in range(5)}
    c = {k: v + 0.08 for k, v in b.items()}
    gate = X.seed_level_gate({int(k): v for k, v in b.items()}, {int(k): v for k, v in c.items()}, 0.02)
    ev = P.PromotionEvidence(cand, base, {"train": leak["train_digest"], "holdout": leak["holdout_digest"]}, "contract123", "suite456",
                             "prereg789", {"base": b, "candidate": c}, {"min_effect": 0.02, "alpha": 0.05, "min_seeds": 5},
                             {"seed_level_gate": True, "no_regression": True, "verifier": True, "no_holdout_leak": True},
                             0.99, leak, gate["ci"])
    for k, v in over.items():
        setattr(ev, k, v)
    return P.sign_evidence(ev, SIGN)


def _reg(backend="upstream", cls=ModelRegistry):
    spec = {"promotion_policy": {"min_seeds": 5}, "models": {"m": {"default": "stable", "aliases": {"stable": "v1"}, "versions": {
        "v1": {"backend": backend, "base_url": "http://x", "served_model": "a", "eval": {"macro_acc": 0.5}, "promoted": True},
        "v2": {"backend": backend, "base_url": "http://x", "served_model": "b", "eval": {"macro_acc": 0.6}, "promoted": True,
               "suite_digest": "suite456"}}}}}
    r = cls(spec, factories={"upstream": lambda **k: MockBackend("up")})
    r.promotion_policy.evidence_public_key, r.promotion_policy.approval_public_key = SIGN.public, APPROVE.public
    r.promotion_policy.memory_ledger = True     # persistent ledger is exercised in tests/test_persistent_ledgers.py
    return r


def _lineage(r, ev, version="v2"):
    """Register the candidate's lineage (required for every non-test promotion)."""
    from vincent.improve.lineage import LineageLedger, sha256_json
    if r.lineage is None:
        r.lineage = LineageLedger()
    r.lineage.append("candidate", "m", version, manifest_sha256=sha256_json(["ckpt", version]),
                     parent_sha256=sha256_json(["ckpt", "v1"]), data_sha256=sha256_json(ev.data_manifest_sha256),
                     config_sha256=sha256_json({"cfg": version}), evidence_sha256=ev.digest())
    return r


def _tok(ev, **kw):
    return P.mint_approval_token(ev.digest(), "operator", APPROVE, **kw)


def test_valid_evidence_and_approval_promote_once():
    r, ev = _reg(), _evidence()
    tok = _tok(ev)
    _lineage(r, ev)
    r.promote("m", "v2", evidence=ev, approval=tok)
    v2 = r.spec["models"]["m"]["versions"]["v2"]
    assert r.resolve("m")[1] == "v2" and v2["promotion_evidence_digest"] == ev.digest() and v2["approved_by"] == "operator"
    r.spec["models"]["m"]["aliases"]["stable"] = "v1"
    with pytest.raises(RegistryError, match="already used"):           # replay of the same token
        r.promote("m", "v2", evidence=ev, approval=tok)


@pytest.mark.parametrize("mutate,match", [
    (lambda ev: setattr(ev, "verifier_pass_rate", 1.0), "signature"),                          # edited after signing
    (lambda ev: P.sign_evidence(ev, SigningKey.generate("evidence")), "signature"),                             # signed with wrong key
    (lambda ev: (ev.per_seed["candidate"].update({k: v - 0.08 for k, v in ev.per_seed["candidate"].items()}), P.sign_evidence(ev, SIGN)),
     "seed-level gate"),                                                                       # verdicts claim pass, numbers say no
    (lambda ev: (ev.leak_proof["holdout_hashes"].append("t3"), P.sign_evidence(ev, SIGN)), "leak"),
    (lambda ev: (setattr(ev, "created_at", time.time() - 30 * 86400), P.sign_evidence(ev, SIGN)), "stale"),
    (lambda ev: (setattr(ev, "base", "m@v0"), P.sign_evidence(ev, SIGN)), "stale"),
    (lambda ev: (setattr(ev, "candidate", "m@v3"), P.sign_evidence(ev, SIGN)), "not m@v2"),
    (lambda ev: (setattr(ev, "suite_digest", "other"), P.sign_evidence(ev, SIGN)), "suite"),
    (lambda ev: (setattr(ev, "verifier_pass_rate", 0.5), P.sign_evidence(ev, SIGN)), "verifier"),
    (lambda ev: (ev.gate_verdicts.update(no_regression=False), P.sign_evidence(ev, SIGN)), "verdicts"),
    (lambda ev: (setattr(ev, "ci", [0.5, 0.9]), P.sign_evidence(ev, SIGN)), "CI"),
])
def test_forged_stale_or_mismatched_evidence_refused(mutate, match):
    r, ev = _reg(), _evidence()
    mutate(ev)
    with pytest.raises(RegistryError, match=match):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev))
    assert r.resolve("m")[1] == "v1"


def test_missing_or_bad_approval_refused():
    r, ev = _reg(), _evidence()
    with pytest.raises(RegistryError, match="PromotionEvidence"):
        r.promote("m", "v2")
    with pytest.raises(RegistryError, match="approval token required"):
        r.promote("m", "v2", evidence=ev)
    other = _evidence(verifier_pass_rate=0.98)
    with pytest.raises(RegistryError, match="different evidence"):
        r.promote("m", "v2", evidence=ev, approval=_tok(other))
    with pytest.raises(RegistryError, match="expired"):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev, ttl_s=-1))
    forged = replace(_tok(ev), mac="0" * 64)
    with pytest.raises(RegistryError, match="approval token signature"):
        r.promote("m", "v2", evidence=ev, approval=forged)
    with pytest.raises(P.PromotionError, match="cannot sign 'approval'"):   # agent only holds the evidence key
        P.mint_approval_token(ev.digest(), "agent", SIGN)
    agent_minted = replace(_tok(ev), mac=SIGN.sign(_tok(ev).message().encode()))  # evidence-key signature as approval
    with pytest.raises(RegistryError, match="approval token signature"):
        r.promote("m", "v2", evidence=ev, approval=agent_minted)
    rogue = P.mint_approval_token(ev.digest(), "agent", SigningKey.generate("approval"))   # unknown approval key
    with pytest.raises(RegistryError, match="approval token signature"):
        r.promote("m", "v2", evidence=ev, approval=rogue)
    assert r.resolve("m")[1] == "v1"


def test_fail_closed_without_keys(monkeypatch):
    monkeypatch.delenv(P.SIGNING_ENV, raising=False)
    monkeypatch.delenv(P.APPROVAL_ENV, raising=False)
    r, ev = _reg(), _evidence()
    monkeypatch.delenv(P.EVIDENCE_PUB_ENV, raising=False)
    monkeypatch.delenv(P.APPROVAL_PUB_ENV, raising=False)
    r.promotion_policy.evidence_public_key = r.promotion_policy.approval_public_key = None
    with pytest.raises(RegistryError, match="not configured"):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev))
    with pytest.raises(P.PromotionError):
        P.mint_approval_token(ev.digest(), "op", b"")


def test_mock_promotions_exempt_unless_policy_always_and_never_rejected_for_real():
    r = _reg("mock")
    r.promote("m", "v2")
    assert r.resolve("m")[1] == "v2"
    r2 = _reg("mock")
    r2.promotion_policy.require_evidence = "always"
    with pytest.raises(RegistryError):
        r2.promote("m", "v2")
    r3 = _reg()
    r3.promotion_policy.require_evidence = "never"
    with pytest.raises(RegistryError, match="only allowed for mock"):
        r3.promote("m", "v2")
    assert P.PromotionPolicy.from_spec({"approval_key": "x"}).approval_key is None     # keys never come from YAML


def test_canary_requires_evidence_upfront_promotes_with_it_and_hot_swap_is_gated():
    r = _reg(cls=ManagedRegistry)
    with pytest.raises(RegistryError, match="PromotionEvidence"):
        RolloutController(r, "m", "v2")
    with pytest.raises(RegistryError, match="hot_swap refused"):
        r.hot_swap("m", "v2")
    ev = _evidence()
    _lineage(r, ev)
    ro = RolloutController(r, "m", "v2", SLO(min_requests=3, max_p95_ratio=1e6), stages=(0.5, 1.0), evidence=ev, approval=_tok(ev))
    ro.start()
    for _ in range(60):
        r.get("m")[1].generate([{"role": "user", "content": "q"}])
        if ro.evaluate() != "running":
            break
    assert ro.state == "promoted" and r.resolve("m")[1] == "v2" and r.get("m")[0] == "m@v2"
    # rollback path: a later stale-evidence canary is rolled back by the registry gate, stable unchanged
    r.spec["models"]["m"]["versions"]["v3"] = dict(r.spec["models"]["m"]["versions"]["v2"], served_model="c")
    ev3 = _evidence(cand="m@v3", base="m@v2")
    _lineage(r, ev3, "v3")
    ro3 = RolloutController(r, "m", "v3", SLO(min_requests=3, max_p95_ratio=1e6), stages=(1.0,), evidence=ev3, approval=_tok(ev3))
    ro3.start()
    r.spec["models"]["m"]["aliases"]["stable"] = "v1"            # stable moved under the canary -> evidence now stale
    for _ in range(10):
        r.get("m")[1].generate([{"role": "user", "content": "q"}])
    assert ro3.evaluate() == "rolled_back" and "stale" in ro3.events[-1]["reason"]


def test_evidence_roundtrips_json():
    ev = _evidence()
    ev2 = P.PromotionEvidence.from_json(json.loads(json.dumps(ev.to_json())))
    assert ev2.digest() == ev.digest() and ev2.signature == ev.signature
