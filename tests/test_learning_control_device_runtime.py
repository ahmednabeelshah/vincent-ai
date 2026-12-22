"""Public CPU contracts only; no checkpoint access or provider job."""
import copy

import pytest
import torch

from vincent.learning_control import control as C, lowmem as LM, mechanisms as M, native_job as N, traces
from vincent.learning_control import device_runtime as D
from vincent.learning_core.run_arm import get_tokenizer
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids

torch.set_num_threads(1)


def fixture():
    tok = get_tokenizer()
    model = M.ControlLM(build_testbed(tok, digit_token_ids(tok), seed=31, max_seq_len=256).base, ())
    enc = C.ControlEncoder(tok, "digit", "trace")
    return model, enc, traces.generate(8, 123)


def test_cpu_batch_and_one_step_exact():
    model, enc, tasks = fixture()
    other = copy.deepcopy(model)
    args = (tasks[:2], [0, 1])
    assert all(torch.equal(a, b) for a, b in zip(enc.batch(*args), D.DeviceEncoder(enc, "cpu").batch(*args)))
    cfg = dict(bs=2, micro_bs=2, lr=5e-4, seed=7, branch_mode="recompute")
    ref = LM.LowMemTrainer(model, enc, **cfg)
    candidate = D.DeviceLowMemTrainer(other, enc, **cfg)
    ref_loss = ref.step(tasks[:2], 3)
    out = candidate.timed_step(tasks[:2], 3)
    assert ref_loss == out["loss"] and out["steps"] == 1
    assert out["elapsed_s"] > 0 and "peak_reserved_bytes" not in out
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items())
    assert all(torch.equal(a.grad, b.grad) if a.grad is not None else b.grad is None
               for a, b in zip(model.parameters(), other.parameters()))


def test_existing_metrics_and_readonly_view():
    model, enc, tasks = fixture()
    model.eval()
    view = D.CpuMetricView(model).eval()
    assert N.trace_eval(model, enc, tasks[:2]) == N.trace_eval(view, enc, tasks[:2])
    with pytest.raises(RuntimeError, match="read only"):
        view(enc.batch(tasks[:2], [0, 1])[0])


def test_no_invalid_objective_or_public_gpu(monkeypatch):
    model, enc, _ = fixture()
    with pytest.raises(ValueError, match="choice_aux"):
        D.DeviceLowMemTrainer(model, enc, choice_aux=.5)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(RuntimeError, match="private"):
        D.admit_a10g(1)


def test_nonfinite_gradient_aborts_before_update(monkeypatch):
    model, enc, _ = fixture()
    trainer = D.DeviceLowMemTrainer(model, enc, bs=2, micro_bs=2)
    before = [p.detach().clone() for p in model.parameters()]
    def broken(self, tasks, rots):
        p = self.params[0]
        p.grad = torch.full_like(p, float("nan"))
        return 1.0
    monkeypatch.setattr(LM.LowMemTrainer, "_backward", broken)
    with pytest.raises(FloatingPointError):
        trainer.step(tasks, 3) if False else trainer.step(traces.generate(2, 5), 3)
    assert trainer.step_count == 0
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), before))
