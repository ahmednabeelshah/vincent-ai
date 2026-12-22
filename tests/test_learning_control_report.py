"""Reporting completeness for the learning control pilot v3.1: every accuracy, exact reproduction, token, retention and per arm comparison metric is
present, finite, flat (plain numbers, depth 2) and consistent with the existing paired summary; exact generation equivalence; the successful low memory
training implementation is byte for byte unchanged. CPU only, random stand-in weights, no private data, no network."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from vincent.learning_control import control as C
from vincent.learning_control import native_job as N
from vincent.learning_control import report as R
from vincent.learning_control import traces

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
# git blob sha1 of the training implementation that passed verification (CI 50845674041) and the native pilot (run 597489853552873)
TRAINING_PINS = {"vincent/learning_control/lowmem.py": "2baf2212fc7fc91b8bc940b75d37bd22830c6802",
                 "vincent/learning_control/control.py": "e8042cffc231cff12db0e8d120c383bff114aa04",
                 "vincent/learning_control/native_job.py": "88f4776e0c72158aff412876da321f3bc5e85fe1"}
CFG = {"seed": 0, "steps": 2, "bs": 2, "lr": 1e-3, "n_train": 16, "eval_tasks": 6, "log_every": 1, "micro_bs": 2, "aux_mode": "exact", "branch_mode": "recompute"}


@pytest.fixture(scope="module")
def setup():
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.learning_core.run_arm import get_tokenizer
    model, _ = build_bench_model(scale=0.05, max_seq_len=256)
    return model, get_tokenizer()


@pytest.fixture(scope="module")
def receipt(setup):
    from vincent.learning_core import tasks as LT
    from vincent.learning_core.encoding import Encoder
    model, tok = setup
    lc_enc = Encoder(tok, "digit", "scratch2", max_len=112)
    lc_tasks = LT.generate(12, split="test", seed=300, strict=False)
    return N.run_job(model, tok, CFG, deadline=None, retention=(lc_enc, lc_tasks, R.retention_full))


def test_training_implementation_is_unchanged():
    for path, pin in TRAINING_PINS.items():
        b = (ROOT / path).read_bytes()
        assert hashlib.sha1(b"blob " + str(len(b)).encode() + bytes((0,)) + b).hexdigest() == pin, path


def test_complete_report_has_every_metric_flat_numeric_and_json_safe(receipt):
    assert receipt["status"] == "COMPLETE"
    rep = R.summarize(receipt)
    assert R.missing(rep) == []
    R.check_shape(rep)
    assert rep["learning_report"] == {"version": 2, "states": 3, "complete": 1}
    json.dumps(rep, allow_nan=False)
    for s in R.STATES:
        blk = rep["learning_" + s]
        for k in R.STATE_KEYS:
            assert isinstance(blk[k], (int, float)) and not isinstance(blk[k], bool)
        assert 0.0 <= blk["trace_exact"] <= 1.0 and 0.0 <= blk["trace_token_acc"] <= 1.0 and 0.0 <= blk["retention_exact"] <= 1.0
        assert blk["trace_tasks"] == CFG["eval_tasks"] and blk["trace_examples"] == 4 * CFG["eval_tasks"] and blk["retention_tasks"] == 12
    for arm in R.ARMS:
        for k in R.ARM_ONLY_KEYS:
            assert rep["learning_" + arm][k] >= 0


def test_report_values_equal_the_receipt_and_the_paired_summary(receipt):
    rep = R.summarize(receipt)
    p = N.paired_summary(receipt)
    d = rep["learning_delta"]
    assert d["trace_exact"] == pytest.approx(p["trace_exact_gain"], abs=2e-4)
    assert d["trace_token_acc"] == pytest.approx(p["token_acc_gain"], abs=2e-4)
    assert d["trace_response_ce"] == pytest.approx(p["response_ce_delta"], abs=2e-4)
    assert d["retention_response_ce"] == pytest.approx(p["retention_ce_delta_vs_control"], abs=2e-4)
    assert rep["learning_vs_step0_choice_aux"]["retention_response_ce"] == pytest.approx(p["retention_ce_delta_vs_step0"], abs=2e-4)
    assert rep["learning_vs_step0_choice_aux"]["trace_exact"] == pytest.approx(p["trace_exact_vs_step0"], abs=2e-4)
    for arm in R.ARMS:
        f = receipt["arms"][arm]["final"]
        r = rep["learning_" + arm]
        assert r["trace_response_ce"] == pytest.approx(f["trace"]["response_ce"], abs=1e-6)
        assert r["trace_exact"] == pytest.approx(f["trace"]["trace_exact"], abs=1e-6)
        assert r["retention_token_acc"] == pytest.approx(f["retention"]["response_token_acc"], abs=1e-6)
        assert r["train_loss_last"] == pytest.approx(receipt["arms"][arm]["loss_last"], abs=1e-6)
        assert rep["dev_" + arm]["teacher_forced_accuracy"] == r["trace_token_acc"] and rep["dev_" + arm]["generated_exact"] == r["trace_tasks_exact_all_rotations"]
    # every per arm comparison is arm minus control (or minus step 0), recomputable from the states
    for k in R.DELTA_KEYS:
        assert d[k] == pytest.approx(rep["learning_choice_aux"][k] - rep["learning_control"][k], abs=2e-6)
        assert rep["learning_vs_step0_control"][k] == pytest.approx(rep["learning_control"][k] - rep["learning_step0"][k], abs=2e-6)


def test_incomplete_receipts_are_flagged_not_hidden(receipt):
    cut = {"step0": receipt["step0"], "arms": {"control": receipt["arms"]["control"]}, "status": "TRUNCATED"}
    rep = R.summarize(cut)
    miss = R.missing(rep)
    assert rep["learning_report"]["complete"] == 0 and any("choice_aux" in m for m in miss) and any(m.startswith("learning_delta") for m in miss)
    assert R.missing({}) != [] and R.summarize({"arms": {}})["learning_report"]["states"] == 0


def test_shape_check_rejects_strings_lists_nan_and_deep_nesting():
    ok = {"a": {"x": 1, "y": 0.5, "z": True}}
    R.check_shape(ok)
    for bad in ({"a": {"x": "s"}}, {"a": {"x": [1, 2]}}, {"a": {"x": float("nan")}}, {"a": {"x": {"y": 1}}}, {"a": 1}):
        with pytest.raises(ValueError):
            R.check_shape(bad)


def test_retention_full_matches_learning_core_teacher_forced_and_counts_exact(setup):
    from vincent.learning_core import tasks as LT
    from vincent.learning_core.encoding import Encoder
    from vincent.learning_core.train import teacher_forced
    model, tok = setup
    enc = Encoder(tok, "digit", "scratch2", max_len=112)
    tasks = LT.generate(20, split="test", seed=301, strict=False)
    a, b = teacher_forced(model, enc, tasks), R.retention_full(model, enc, tasks, bs=7)
    assert b["response_ce"] == pytest.approx(a["response_ce"], rel=1e-4) and b["response_token_acc"] == pytest.approx(a["response_token_acc"], abs=1e-9)
    assert b["tasks"] == 20 and 0.0 <= b["response_exact"] <= b["response_token_acc"] + 1e-9

    class Oracle(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], x.shape[1], 50000)
            for k in range(x.shape[0]):
                for p in range(x.shape[1] - 1):
                    out[k, p, int(x[k, p + 1])] = 10.0
            return {"logits": out}
    o = R.retention_full(Oracle(), enc, tasks[:5])
    assert o["response_exact"] == 1.0 and o["response_token_acc"] == 1.0


def test_exact_generation_equals_teacher_forced_exact_reproduction(setup):
    """A greedy decode reproduces the gold response iff the teacher forced argmax is right at every response position (checked with a prefix
    memorizer that is right on some examples and wrong at one response token on others)."""
    _, tok = setup
    enc = C.ControlEncoder(tok, "digit", "trace")
    tasks = traces.generate(8, 3)
    jobs = [(t, enc.example(t, 0)) for t in tasks]
    rows = [r for _, r in jobs if r is not None]
    assert len(rows) >= 6
    table = {}
    for r in rows:
        ids = r["input_ids"]
        for p in range(len(ids) - 1):
            table[tuple(ids[:p + 1])] = ids[p + 1]
    resp = [[i for i, l in enumerate(r["labels"]) if l != -100] for r in rows]
    vocab = max(max(r["input_ids"]) for r in rows) + 2
    for k in range(0, len(rows), 2):                      # corrupt every other example at its last response token
        ids, last = rows[k]["input_ids"], resp[k][-1]
        table[tuple(ids[:last])] = (ids[last] + 1) % vocab

    class Memorizer(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], x.shape[1], vocab)
            for b in range(x.shape[0]):
                for p in range(x.shape[1]):
                    out[b, p, table.get(tuple(x[b, :p + 1].tolist()), 0)] = 10.0
            return {"logits": out}
    model = Memorizer()
    generated = []
    for r, idx in zip(rows, resp):
        prefix, got = list(r["input_ids"][:idx[0]]), []
        for i in idx:
            nxt = int(model(torch.tensor([prefix]))["logits"][0, -1].argmax())
            got.append(nxt)
            prefix.append(nxt)
        generated.append(float(got == [r["input_ids"][i] for i in idx]))
    tf = N.trace_eval(model, enc, tasks, rotations=(0,))
    assert tf["per_task_exact"] == generated and 0.0 < sum(generated) < len(generated)
    assert tf["trace_exact"] == pytest.approx(sum(generated) / len(generated), abs=1e-4)


FIX = ROOT / "tests" / "fixtures"


def test_bounded_view_model_reproduces_the_observed_probe_run_exactly():
    """Calibration: what probe run 1033367392754187 was sent and what its bounded report returned."""
    sent = json.loads((FIX / "learning_control_probe1_sent.json").read_text())
    seen = json.loads((FIX / "learning_control_probe1_observed.json").read_text())
    assert R.bounded_view(sent) == seen


def test_probe1_report_shape_was_incomplete_and_the_old_names_are_the_dropped_ones():
    sent = json.loads((FIX / "learning_control_probe1_sent.json").read_text())
    gone = R.missing_after_bounded(sent)
    assert gone and any(p.startswith("dev_delta") for p in gone)
    seen = R.bounded_view(sent)
    assert "trace_exact" not in seen["learning_control"] and "retention_token_acc" not in seen["learning_control"]
    assert seen["learning_control"]["retention_exact"] == 0.05011 and seen["dev_control"]["teacher_forced_accuracy"] == 0.4111


def test_every_required_metric_survives_the_bounded_report(receipt):
    rep = R.summarize(receipt)
    assert R.missing(rep) == [] and R.missing_after_bounded(rep) == []
    for path in R.required_paths():
        assert not any(part in path for part in R.FORBIDDEN_NAME_PARTS), path
    seen = R.bounded_view(rep)
    assert seen["dev_delta"]["exact"] == rep["dev_delta"]["exact"] and seen["retention_vs_step0_choice_aux"]["accuracy"] == rep["retention_vs_step0_choice_aux"]["accuracy"]
    # alias values equal the underlying metrics
    for s in R.STATES:
        d, r, l = rep["dev_" + s], rep["retention_" + s], rep["learning_" + s]
        assert d["accuracy"] == l["trace_token_acc"] and d["exact"] == l["trace_exact"] and d["acc"] == l["trace_letter_acc"] and d["mean_nll"] == l["trace_letter_ce"]
        assert r["accuracy"] == l["retention_token_acc"] and r["exact"] == l["retention_exact"]
    p = N.paired_summary(receipt)
    assert rep["dev_delta"]["exact"] == pytest.approx(p["trace_exact_gain"], abs=2e-4) and rep["dev_delta"]["accuracy"] == pytest.approx(p["token_acc_gain"], abs=2e-4)
    assert rep["dev_delta"]["loss"] == pytest.approx(p["response_ce_delta"], abs=2e-4)


def test_truncated_receipt_is_flagged_after_the_bounded_report_too(receipt):
    cut = {"step0": receipt["step0"], "arms": {"control": receipt["arms"]["control"]}, "status": "TRUNCATED"}
    rep = R.summarize(cut)
    assert R.missing_after_bounded(rep) and rep["learning_report"]["complete"] == 0
