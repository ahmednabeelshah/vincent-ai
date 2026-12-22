"""bank_job on the expanded stand-in model (reduced scale, random weights): read only, deterministic baseline, per bank omission, truncation, flat report. CPU only."""
import ast
import pytest
import torch

from vincent.learning_control import bank_job as B
from vincent.learning_control import report as R

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def setup():
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.learning_core.run_arm import get_tokenizer
    model, _ = build_bench_model(scale=0.05, max_seq_len=256)
    return model, get_tokenizer()


def _ret(tok):
    from vincent.learning_core import tasks as LT
    from vincent.learning_core.encoding import Encoder
    return Encoder(tok, "digit", "scratch2", max_len=112), LT.generate(6, split="test", seed=300, strict=False), None


CFG = {"seed": 0, "eval_tasks": 4, "rotations": [0], "eval_bs": 4, "max_len": 200}


def test_bank_job_is_read_only_deterministic_and_covers_every_bank(setup):
    model, tok = setup
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    calls = []
    r = B.run_bank_job(model, tok, CFG, deadline=None, guard=lambda: calls.append(1))
    assert r["status"] == "COMPLETE" and r["parameters_unchanged"] and r["frozen_unchanged"]
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert r["n_banks"] == len(model.peer_ids) == len(r["banks"]) and [b["repo"] for b in r["banks"]] == list(model.peer_ids)
    assert r["base"]["ce"] == r["base_repeat"]["ce"] and r["base"]["acc"] == r["base_repeat"]["acc"]      # deterministic: any difference below is the bank
    assert len(calls) == 2 + len(model.peer_ids)
    assert any(b["ce"] != r["base"]["ce"] for b in r["banks"])                                                # at least one bank changes the output
    assert r["base"]["examples"] == 4


def test_bank_job_has_no_optimizer_and_no_writes():
    src = open(B.__file__).read()
    tree = ast.parse(src)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for banned in ("optim", "AdamW", "backward", "step", "ControlTrainer", "LowMemTrainer", "save", "write_text", "open"):
        assert banned not in names, banned
    assert "torch.no_grad" in src


def test_report_is_flat_bounded_safe_and_complete(setup):
    model, tok = setup
    r = B.run_bank_job(model, tok, CFG, deadline=None, retention=_ret(tok))
    rep = B.summarize_banks(r)
    R.check_shape(rep)
    assert B.missing(rep) == [] and rep["bank_report"] == {"version": 1, "complete": 1}
    assert rep["bank_summary"]["n_banks"] == len(model.peer_ids) and rep["bank_summary"]["repeat_d_ce"] == 0
    assert set(k for k in rep if k.startswith("bank_") and k[5:].isdigit()) == {"bank_%02d" % i for i in range(len(model.peer_ids))}
    seen = R.bounded_view(rep)
    assert seen == rep                                                  # no key is dropped by the bounded run report (no forbidden name, no depth loss)
    for name, blk in rep.items():
        assert not any(p in name for p in R.FORBIDDEN_NAME_PARTS) and all(not any(p in k for p in R.FORBIDDEN_NAME_PARTS) for k in blk)


def test_deadline_truncates_and_marks_the_report_incomplete(setup):
    model, tok = setup
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]
    r = B.run_bank_job(model, tok, CFG, deadline=12.0, clock=clock)
    assert r["status"] == "TRUNCATED" and len(r["banks"]) < len(model.peer_ids) and r["parameters_unchanged"]
    rep = B.summarize_banks(r)
    assert rep["bank_report"]["complete"] == 0


def test_summary_arithmetic_on_a_synthetic_receipt():
    base = {"ce": 1.0, "acc": 0.6, "exact": 0.1, "letter": 0.25, "ret_ce": 2.0, "ret_acc": 0.5, "ret_exact": 0.0}
    banks = [dict(base, index=0, ce=1.30, acc=0.5), dict(base, index=1, ce=1.02), dict(base, index=2, ce=1.00), dict(base, index=3, ce=0.99)]
    rec = {"status": "COMPLETE", "n_banks": 4, "base": base, "base_repeat": dict(base), "banks": banks}
    s = B.summarize_banks(rec)["bank_summary"]
    assert s["n_ce_large"] == 1 and s["n_ce_medium"] == 1 and s["n_ce_small"] == 2
    assert s["max_d_ce"] == 0.3 and s["min_d_ce"] == -0.01 and s["share_top1_of_positive"] == round(0.3 / 0.32, 6)
