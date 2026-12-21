"""native_job on the expanded stand-in model (reduced scale, random weights): matched arms, exact restore, truncation, no overlap. CPU only."""
import pytest
import torch

from vincent.learning_control import native_job as N

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def setup():
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    from vincent.learning_core.run_arm import get_tokenizer
    model, _ = build_bench_model(scale=0.05, max_seq_len=256)
    return model, get_tokenizer()


CFG = {"seed": 0, "steps": 3, "bs": 2, "lr": 1e-3, "n_train": 24, "eval_tasks": 8, "log_every": 1}


def test_run_job_is_matched_deterministic_and_restores_the_parent(setup):
    model, tok = setup
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    a = N.run_job(model, tok, CFG, deadline=None)
    assert a["status"] == "COMPLETE" and a["frozen_unchanged"] and a["trainable_restored"]
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    b = N.run_job(model, tok, CFG, deadline=None)
    assert a["arms"]["control"]["final"]["trace"]["response_ce"] == b["arms"]["control"]["final"]["trace"]["response_ce"]
    assert a["step0"]["trace"]["examples"] == 32 and a["trainable_params"] > 1000
    s = N.paired_summary(a)
    assert s["status"] == "COMPLETE" and "trace_exact_gain" in s


def test_guard_is_called_every_step_and_can_stop_the_job(setup):
    model, tok = setup
    calls = []

    def guard():
        calls.append(1)
        if len(calls) > 4:
            raise MemoryError("envelope")
    with pytest.raises(MemoryError):
        N.run_job(model, tok, dict(CFG, steps=10), deadline=None, guard=guard)
    assert len(calls) == 5


def test_zero_steps_equal_step0_for_both_arms(setup):
    model, tok = setup
    r = N.run_job(model, tok, dict(CFG, steps=0), deadline=None)
    for arm in r["arms"].values():
        assert arm["final"]["trace"]["response_ce"] == r["step0"]["trace"]["response_ce"]


def test_deadline_truncates_and_voids_the_comparison(setup):
    model, tok = setup
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]
    r = N.run_job(model, tok, dict(CFG, steps=50), deadline=8.0, clock=clock)
    assert r["status"] == "TRUNCATED" and r["trainable_restored"] and N.paired_summary(r) == {"status": "TRUNCATED"}


def test_trace_exact_is_the_exact_greedy_reproduction_rate(setup):
    """With a model that always predicts the gold token, trace_exact is 1 (greedy decoding equals the teacher forced argmax at every position)."""
    from vincent.learning_control import control as C
    model, tok = setup
    enc = C.ControlEncoder(tok, "digit", "trace")
    from vincent.learning_control import traces
    ev = traces.generate(8, 3)

    class Oracle(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], x.shape[1], 777)
            for k in range(x.shape[0]):
                for p in range(x.shape[1] - 1):
                    out[k, p, int(x[k, p + 1])] = 10.0
            return {"logits": out}
    r = N.trace_eval(Oracle(), enc, ev)
    assert r["trace_exact"] == 1.0 and r["response_ce"] < 0.1 and r["response_token_acc"] == 1.0 and r["letter_acc_given_gold_trace"] == 1.0
