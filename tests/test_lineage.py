"""Model lineage ledger: hash chain, tamper detection, promotion gate, verified rollback, LLM-judge guard."""
import sqlite3

import pytest
import torch

from vincent.improve import promotion as P
from vincent.security.signing import SigningKey
from vincent.improve.lineage import (LineageError, LineageLedger, assert_executed_scores, model_judged_fields,
                                     sha256_json, verify_exported)
from vincent.serve.registry import ModelRegistry, RegistryError
from tests.test_crossseed_promotion import SIGN, _evidence, _lineage, _reg, _tok

H = lambda s: sha256_json(s)          # noqa: E731


def _cand(led, v, parent=""):
    return led.append("candidate", "m", v, manifest_sha256=H(["m", v]), parent_sha256=parent, data_sha256=H("d" + v),
                      config_sha256=H("c" + v), evidence_sha256=H("e" + v))


def test_chain_appends_and_verifies(tmp_path):
    led = LineageLedger(tmp_path / "l.db")
    _cand(led, "v1")
    _cand(led, "v2", parent=H(["m", "v1"]))
    led.append("promote", "m", "v2", manifest_sha256=H(["m", "v2"]))
    assert led.verify_chain() == 3
    assert [r["version"] for r in led.ancestry("m", "v2")] == ["v2", "v1"]
    head = led.export(tmp_path / "l.jsonl")
    assert verify_exported((tmp_path / "l.jsonl").read_text().splitlines(), head) == 3
    led.close()
    assert LineageLedger(tmp_path / "l.db").verify_chain(head) == 3      # persists across restarts


def test_candidate_requires_digests_and_hex():
    led = LineageLedger()
    with pytest.raises(LineageError, match="data, config"):
        led.append("candidate", "m", "v1", manifest_sha256=H(1))
    with pytest.raises(LineageError, match="hex"):
        led.append("candidate", "m", "v1", manifest_sha256="nothex")
    with pytest.raises(LineageError, match="unknown"):
        led.append("delete", "m", "v1", manifest_sha256=H(1))


def test_update_and_delete_blocked_by_triggers(tmp_path):
    led = LineageLedger(tmp_path / "l.db")
    _cand(led, "v1")
    with pytest.raises(sqlite3.IntegrityError):
        led._db.execute("UPDATE lineage SET version='v9'")
    with pytest.raises(sqlite3.IntegrityError):
        led._db.execute("DELETE FROM lineage")


@pytest.mark.parametrize("attack", ["edit", "delete_middle", "truncate"])
def test_tamper_detected_even_with_triggers_dropped(tmp_path, attack):
    led = LineageLedger(tmp_path / "l.db")
    for v in ("v1", "v2", "v3"):
        _cand(led, v)
    head = led.head()
    db = led._db
    db.execute("DROP TRIGGER lineage_no_update")
    db.execute("DROP TRIGGER lineage_no_delete")
    if attack == "edit":
        db.execute("UPDATE lineage SET evidence_sha256=? WHERE seq=2", (H("forged"),))
    elif attack == "delete_middle":
        db.execute("DELETE FROM lineage WHERE seq=2")
    else:
        db.execute("DELETE FROM lineage WHERE seq=3")
    with pytest.raises(LineageError):
        led.verify_chain(head)
    if attack != "truncate":
        with pytest.raises(LineageError):
            _cand(led, "v4")                    # appends refuse a broken chain


def test_registry_refuses_promotion_without_lineage_or_with_mismatch():
    r, ev = _reg(), _evidence()
    with pytest.raises(RegistryError, match="lineage ledger"):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev))
    r.lineage = LineageLedger()
    with pytest.raises(RegistryError, match="no lineage record"):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev))
    other = _evidence()
    other.created_at += 1
    _lineage(r, P.sign_evidence(other, SIGN))                   # lineage for different evidence
    with pytest.raises(RegistryError, match="evidence digest differs"):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev))
    assert r.resolve("m")[1] == "v1"


def test_promotion_appends_record_with_approval_id():
    r, ev = _reg(), _evidence()
    tok = _tok(ev)
    _lineage(r, ev)
    r.promote("m", "v2", evidence=ev, approval=tok)
    rows = r.lineage.find("m", "v2", "promote")
    assert len(rows) == 1 and rows[0]["approval_id"] == tok.token_id() and rows[0]["evidence_sha256"] == ev.digest()


@pytest.mark.parametrize("record", [
    {"macro_acc": 0.9, "llm_judge_score": 0.8},
    {"macro_acc": 0.9, "score_source": "gpt-judge"},
    {"per_task": [{"pass": 1, "judgement": "good"}]},
    {"win_rate": 0.7},
    {"macro_acc": 0.9, "reward_model": 2.1},
])
def test_guard_refuses_model_judged_evidence(record):
    assert model_judged_fields(record)
    with pytest.raises(LineageError, match="model-generated"):
        assert_executed_scores(record)


def test_guard_accepts_executed_scores_and_existing_evidence():
    assert_executed_scores({"macro_acc": 0.6, "score_source": "executed_verifier", "pass_at_1": 0.4})
    assert_executed_scores(_evidence().body())


def test_registry_and_verify_evidence_refuse_llm_judge():
    r, ev = _reg("mock"), _evidence()
    r.spec["models"]["m"]["versions"]["v2"]["eval"]["judge_score"] = 0.99
    with pytest.raises(RegistryError, match="model-generated"):
        r.promote("m", "v2")                                           # even a test promotion
    ev.gate["score_source"] = "llm_judge"
    P.sign_evidence(ev, SIGN)
    pol = P.PromotionPolicy(evidence_public_key=SIGN.public)
    with pytest.raises(P.PromotionError, match="model-generated"):
        P.verify_evidence(ev, "m@v2", "m@v1", pol)


def _tiny_ckpt(directory, seed):
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import TinyConfig, TinyLM
    torch.manual_seed(seed)
    return save_tinylm(TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32, max_len=16)), directory)


def test_rollback_to_earlier_promoted_version_verifies_manifest(tmp_path):
    sha1 = _tiny_ckpt(tmp_path / "c1", 1)
    sha2 = _tiny_ckpt(tmp_path / "c2", 2)
    led = LineageLedger()
    spec = {"models": {"m": {"aliases": {"stable": "v1"}, "versions": {
        "v1": {"backend": "tinylm", "path": str(tmp_path / "c1"), "manifest_sha256": sha1, "eval": {"macro_acc": .5}, "promoted": True},
        "v2": {"backend": "tinylm", "path": str(tmp_path / "c2"), "manifest_sha256": sha2, "eval": {"macro_acc": .6}, "promoted": True},
        "v3": {"backend": "tinylm", "path": str(tmp_path / "c2"), "manifest_sha256": sha2, "eval": {"macro_acc": .6}, "promoted": True}}}},
        "promotion_policy": {"require_evidence": "never"}}
    r = ModelRegistry(spec, lineage=led, test_backends=("tinylm",))
    for v, sha, parent in (("v1", sha1, ""), ("v2", sha2, sha1)):
        led.append("candidate", "m", v, manifest_sha256=sha, parent_sha256=parent, data_sha256=H("d"),
                   config_sha256=H("c"), evidence_sha256=H(v))
        r.promote("m", v)
    assert r.resolve("m")[1] == "v2"
    with pytest.raises(RegistryError, match="never promoted"):
        r.rollback("m", "v3")
    row = r.rollback("m", "v1", actor="op")
    assert r.resolve("m")[1] == "v1" and row["event"] == "rollback" and row["manifest_sha256"] == sha1
    weights = next(p for p in (tmp_path / "c1").iterdir() if p.name != "manifest.json")
    weights.write_bytes(weights.read_bytes() + b"x")                    # checkpoint tampered on disk
    with pytest.raises(RegistryError, match="modified"):
        r.rollback("m", "v1")
    assert led.verify_chain() == 5
