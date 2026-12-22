"""CPU contracts of the progressive native campaign on the stand-in testbed: gates, stage switch, matched arms, candidates, flat report. No GPU, no checkpoint."""
import json
from pathlib import Path

import pytest
import torch

from vincent.learning_control import campaign as CP
from vincent.learning_control import control as C
from vincent.learning_control import mechanisms as M
from vincent.learning_control import report as RP
from vincent.learning_control import traces
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

torch.set_num_threads(1)
CFG = {"seed": 5, "n_train": 24, "max_len": 250, "bs": 2, "micro_bs": 2, "lr": 5e-4, "rehearse_n": 1, "milestones": [2, 4], "switch": 2, "min_horizon": 4,
       "gen_tasks": 2, "n_tf": 4, "parity_batch": 2}


def parent():
    tok = get_tokenizer()
    return M.ControlLM(build_testbed(tok, digit_token_ids(tok), seed=31, max_seq_len=256).base, ()), tok


def test_class_weighted_encoder_and_matched_null():
    model, tok = parent()
    t = traces.generate(6, 4)
    e = CP.ClassWeightedEncoder(tok, wmap=CP.WEIGHTS, null=False, seed=1, max_len=250)
    n = CP.ClassWeightedEncoder(tok, wmap=CP.WEIGHTS, null=True, seed=1, max_len=250)
    plain = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    a, b, p = e.example(t[0], 0), n.example(t[0], 0), plain.example(t[0], 0)
    assert a["input_ids"] == p["input_ids"] == b["input_ids"] and a["labels"] == p["labels"]
    wa = sorted(w for w, l in zip(a["weights"], a["labels"]) if l != -100)
    wb = sorted(w for w, l in zip(b["weights"], b["labels"]) if l != -100)
    assert wa == wb and max(wa) == 3.0 and a["weights"] != b["weights"]           # same multiset, different positions
    assert e.answer_weight != 1.0                                                  # makes the trainers use the weight tensor


def test_stage_switch_and_single_optimizer():
    model, tok = parent()
    total = M.trainable_report(model)["trainable_fp32"]
    assert CP.set_stage(model, "full")["trainable_fp32"] == total
    adapter = CP.set_stage(model, "adapter")["trainable_fp32"]
    assert 0 < adapter < total
    CP.set_stage(model, "full")
    tr = CP.CampaignTrainer(model, C.ControlEncoder(tok, "digit", "trace", max_len=250), bs=2, micro_bs=2, lr=5e-4, seed=1)
    CP.set_stage(model, "adapter")
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tr.step(traces.generate(2, 5), 6)
    moved = [n for n, p in model.named_parameters() if not torch.equal(p, before[n])]
    frozen_lower = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert moved and not (set(moved) & set(frozen_lower))
    CP.set_stage(model, "full")
    tr.step(traces.generate(2, 6), 6)
    assert any(n in frozen_lower for n, p in model.named_parameters() if not torch.equal(p, before[n]))


def test_parity_compare_detects_drift():
    ref = {"loss": 2.0, "logits_l2": 10.0, "logits_mean": 0.5, "grad": {"a": 1.0, "b": 2.0}, "update": {"a": 0.1, "b": 0.2}}
    assert CP.compare_parity(ref, dict(ref))["ok"]
    bad = json.loads(json.dumps(ref))
    bad["grad"]["b"] = 2.5
    assert not CP.compare_parity(ref, bad)["ok"]
    bad = json.loads(json.dumps(ref))
    bad["loss"] = float("nan")
    assert not CP.compare_parity(ref, bad)["ok"]


def test_choose_horizon():
    assert CP.choose_horizon(1.0, 30, 30, 1e9) == 1000
    assert CP.choose_horizon(1.0, 30, 30, 3 * (500 * 1.15 + 3 * 30 + 30) + 1) == 500
    assert CP.choose_horizon(1.0, 30, 30, 100) == 0
    assert CP.choose_horizon(10.0, 30, 30, 6 * 3600) == 500


def test_candidates_need_custodian_marker_and_never_overwrite(tmp_path):
    model, _ = parent()
    root = tmp_path / "ns"
    assert not CP.candidate_allowed(root, "c1")
    with pytest.raises(PermissionError):
        CP.save_candidate(model, root, "c1", "cdr", 2, {})
    root.mkdir()
    (root / CP.MARKER).write_text(json.dumps({"campaign_id": "other", "scope": "candidates", "parent_writes": False}))
    assert not CP.candidate_allowed(root, "c1")
    (root / CP.MARKER).write_text(json.dumps({"campaign_id": "c1", "scope": "candidates", "parent_writes": False}))
    assert CP.candidate_allowed(root, "c1") and not CP.candidate_allowed(None, "c1")
    out = CP.save_candidate(model, root, "c1", "cdr", 2, {"horizon": 4})
    assert out["readback_equal"] == 1
    man = json.loads((root / "cdr" / "step_00002" / "manifest.json").read_text())
    assert man["tensors"] == len(list(model.named_parameters())) and len(man["sha256"]) == 64
    with pytest.raises(FileExistsError):
        CP.save_candidate(model, root, "c1", "cdr", 2, {})


def test_campaign_end_to_end_on_cpu_restores_parent_and_reports_flat(tmp_path):
    model, tok = parent()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    root = tmp_path / "ns"
    root.mkdir()
    (root / CP.MARKER).write_text(json.dumps({"campaign_id": "t", "scope": "candidates", "parent_writes": False}))
    res = CP.run_campaign(model, tok, CFG, device="cpu", deadline=None, custody_root=root, campaign_id="t")
    assert res["parity"]["ok"] and res["scalars"]["horizon"] == 4
    assert res["status"] in ("COMPLETE", "PARTIAL") and res["frozen_unchanged"] == 1 and res["trainable_restored"] == 1
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    c = res["arms"]["control"]
    assert c["complete"] == 1 and c["steps_done"] == 4 and set(c["milestones"]) == {"2", "4"}
    assert res["scalars"]["trainable_cdr_adapter"] < res["scalars"]["trainable_cdr_full"]
    # matched exposure: identical batches mean the control and the treatment saw the same number of main steps; rehearsal only adds examples
    assert res["arms"]["cdr"]["extra_examples"] == 4 and res["arms"]["control"]["extra_examples"] == 0
    flat = CP.flat_report(res)
    assert all(isinstance(v, (int, float)) and v == v for v in flat.values())
    assert not [k for k in flat if any(p in k for p in RP.FORBIDDEN_NAME_PARTS)]
    kept = RP.bounded_view({"result": flat})["result"]
    assert set(kept) == set(flat) and len(flat) < 399                               # every number survives the bounded run report
    for k in ("control_s4_content_acc", "control_s4_gen_acc", "step0_gen_acc", "cdr_s4_derive_acc", "parity_loss_rel", "decision_qualified"):
        assert k in flat
    if res["arms"]["cdr"]["candidates_saved"]:
        assert (root / "cdr" / "step_00002" / "manifest.json").is_file()


def test_gates_hold_without_training(monkeypatch):
    model, tok = parent()
    monkeypatch.setattr(CP, "compare_parity", lambda *a, **k: {"ok": False, "loss_rel": 1.0, "logits_rel": 0.0, "grad_rel": 0.0, "update_rel": 0.0, "groups": 1})
    res = CP.run_campaign(model, tok, CFG, device="cpu", deadline=None)
    assert res["status"] == "HOLD" and res["stage"] == "PARITY" and res["arms"] == {}
    monkeypatch.undo()
    res = CP.run_campaign(model, tok, {**CFG, "min_horizon": 4}, device="cpu", deadline=0.0, clock=lambda: 1.0)
    assert res["status"] == "HOLD" and res["stage"] == "BUDGET" and res["arms"] == {}


def test_decision_rule_is_numeric_and_conservative():
    def m(copy, derive, ce=3.0, cx=0.0, tmpl=0.9, gen=0.2, full=0.0):
        return {"copy_acc": copy, "derive_acc": derive, "ret_ce": ce, "content_exact": cx, "template_acc": tmpl, "gen_acc": gen, "full_exact": full}
    def res(t, c=None, n=None):
        arms = {"control": {"complete": 1, "milestones": {"4": c or m(0.2, 0.2)}}, "cdr": {"complete": 1, "milestones": {"4": t}},
                "cdr_null": {"complete": 1, "milestones": {"4": n or m(0.2, 0.2)}}}
        return {"arms": arms}
    assert CP.decide(res(m(0.3, 0.3)), 4)["qualified"] == 1
    assert CP.decide(res(m(0.3, 0.3), n=m(0.3, 0.3)), 4)["qualified"] == 0          # the null does as well: not content specific
    assert CP.decide(res(m(0.3, 0.3, tmpl=0.8)), 4)["qualified"] == 0               # format guard
    assert CP.decide(res(m(0.3, 0.3, gen=0.1)), 4)["qualified"] == 0                # generation got worse
    assert CP.decide(res(m(0.3, 0.3, gen=0.3)), 4)["strong"] == 1
    assert CP.decide({"arms": {}}, 4)["evaluated"] == 0


def test_micro_batch_falls_back_on_oom_and_holds_when_nothing_fits(monkeypatch):
    model, tok = parent()
    real = CP._probe_steps
    seen = []
    def flaky(model, tok, cfg, plain, enc_letter, train, pool, snap, bs, micro_bs):
        seen.append(micro_bs)
        if micro_bs > 1:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(model, tok, cfg, plain, enc_letter, train, pool, snap, bs, micro_bs)
    monkeypatch.setattr(CP, "_probe_steps", flaky)
    res = CP.run_campaign(model, tok, {**CFG, "micro_bs_options": [4, 2, 1], "milestones": [2], "switch": 1, "min_horizon": 2, "gen_tasks": 1}, device="cpu", deadline=None)
    assert seen[:3] == [4, 2, 1] and res["scalars"]["micro_batch"] == 1 and res["status"] in ("COMPLETE", "PARTIAL")
    monkeypatch.setattr(CP, "_probe_steps", lambda *a, **k: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("simulated")))
    res = CP.run_campaign(model, tok, {**CFG, "micro_bs_options": [4, 2]}, device="cpu", deadline=None)
    assert res["status"] == "HOLD" and res["stage"] == "MEMORY" and res["arms"] == {}
