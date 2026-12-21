"""Low memory exact step: branch parity for every block class, autograd correctness, saved tensor reduction, loss, gradient and optimizer
parity against the unmodified full batch step. CPU only, no private weights, no network."""
import random

import pytest
import torch
import torch.nn.functional as F

from vincent.learning_control import control as C
from vincent.learning_control import lowmem as LM
from vincent.learning_control import lowmem_verify as V
from vincent.learning_control import mechanisms as M
from vincent.learning_control import traces as T
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer
from vincent.neural_fusion.kimi_situ_expansion import PINNED, branch_factory
from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch
from experiments.native_diagnostic_v2 import tasks as V2

torch.set_num_threads(1)
D = 32


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


def fresh_ctl(tok, seed=1, max_len=64):
    base = build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=max_len).base
    return M.ControlLM(base, ())


def _fill(branch, seed):
    g = torch.Generator().manual_seed(seed)
    for name, b in branch.named_buffers():
        if b.dtype == torch.int8:
            b.copy_(torch.randint(-127, 128, b.shape, generator=g, dtype=torch.int8))
        elif name.endswith("_scale"):
            b.copy_(torch.rand(b.shape, generator=g) * 0.02 + 0.005)
    for p in branch.parameters():
        if p.dim() > 0:
            torch.nn.init.normal_(p, std=0.1, generator=g)


def _spec(kind, **extra):
    return {"repo": "r/x", "revision": "v", "kind": kind, "in_dim": 24, "out_dim": 20, "mid_dim": 40, **extra}


def _branches():
    kimi = {"repo": "moonshotai/Kimi-K3", "revision": PINNED["moonshotai/Kimi-K3"][0], "kind": "kimi_situ_expert", "activation": "situ",
            "beta": 4.0, "linear_beta": 25.0, "in_dim": 24, "out_dim": 20, "mid_dim": 40}
    sl = {"repo": "r/x", "revision": "v", "kind": "linear_projection_slice", "projection_scope": "source_linear_rows_not_full_layer", "in_dim": 24, "out_dim": 20}
    return {"swiglu": HeterogeneousPeerBranch(_spec("swiglu_expert"), D), "matrix_proj": HeterogeneousPeerBranch(_spec("matrix_proj"), D),
            "norm_spectral": HeterogeneousPeerBranch({**_spec("norm_spectral"), "out_dim": 24}, D), "linear_slice": branch_factory(sl, D),
            "situ": branch_factory(kimi, D), "swiglu_factory": branch_factory(_spec("swiglu_expert"), D)}


@pytest.mark.parametrize("name", ["swiglu", "matrix_proj", "norm_spectral", "linear_slice", "situ", "swiglu_factory"])
@pytest.mark.parametrize("mode", ["recompute", "checkpoint"])
def test_every_branch_class_is_bitwise_equal_in_forward_and_backward(name, mode):
    b = _branches()[name]
    _fill(b, 7)
    x = torch.randn(3, 9, D, generator=torch.Generator().manual_seed(1))
    grads = {}
    for tag in ("ref", "low"):
        LM.disable(b)
        if tag == "low":
            assert LM.enable(b, mode) == 1
        xi = x.clone().requires_grad_(True)
        for p in b.parameters():
            p.grad = None
        y = b(xi)
        (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
        grads[tag] = (y.detach().clone(), xi.grad.clone(), {n: p.grad.clone() for n, p in b.named_parameters() if p.grad is not None})
    assert torch.equal(grads["ref"][0], grads["low"][0])
    assert torch.equal(grads["ref"][1], grads["low"][1])
    assert grads["ref"][2].keys() == grads["low"][2].keys()
    for k in grads["ref"][2]:
        assert torch.equal(grads["ref"][2][k], grads["low"][2][k]), k
    assert LM.disable(b) == 1


def test_int8_linear_gradcheck_and_no_gradient_for_frozen_buffers():
    g = torch.Generator().manual_seed(0)
    q = torch.randint(-127, 128, (6, 5), generator=g, dtype=torch.int8)
    s = torch.rand(6, generator=g, dtype=torch.float64) + 0.1
    x = torch.randn(3, 5, generator=g, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: LM.Int8Linear.apply(t, q, s), (x,))
    w = dequantize_int8_per_channel(q, s, dtype=torch.float64)
    assert torch.equal(LM.Int8Linear.apply(x, q, s), F.linear(x, w))


def test_unknown_block_class_fails_closed():
    class Odd(HeterogeneousPeerBranch):
        pass
    b = Odd(_spec("swiglu_expert"), D)
    with pytest.raises(ValueError):
        LM.recompute_forward(b, torch.zeros(1, 2, D))


def test_enable_disable_leaves_state_dict_and_forward_untouched(tok):
    ctl = fresh_ctl(tok)
    sd = {k: v.clone() for k, v in ctl.state_dict().items()}
    ids = torch.randint(0, 700, (2, 12))
    with torch.no_grad():
        ref = ctl(ids)["logits"].clone()
    n = LM.enable(ctl, "recompute")
    assert n == len(LM.peer_branches(ctl)) > 0
    assert LM.enable(ctl, "recompute") == n                       # idempotent, no stacking
    assert ctl.state_dict().keys() == sd.keys()
    with torch.no_grad():
        assert torch.equal(ctl(ids)["logits"], ref)
    assert LM.disable(ctl) == n and LM.disable(ctl) == 0
    assert all(torch.equal(v, ctl.state_dict()[k]) for k, v in sd.items())


def test_recompute_removes_the_saved_dequantized_weights_and_checkpoint_removes_more(tok):
    ctl = fresh_ctl(tok)
    V.make_trainable(ctl)
    x, y, _, _, _ = V.make_batch(4, 40, ctl.base.vocab_size, 0)
    off, rec, ckpt = (V.saved_profile(ctl, x, y, m) for m in ("off", "recompute", "checkpoint"))
    assert off["saved_GiB"]["dequantized_frozen_weight_fp32"] > 0
    assert rec["saved_GiB"].get("dequantized_frozen_weight_fp32", 0) < 0.02 * off["saved_GiB"]["dequantized_frozen_weight_fp32"]
    assert rec["total_saved_GiB"] < off["total_saved_GiB"]
    assert ckpt["total_saved_GiB"] < rec["total_saved_GiB"]


@pytest.mark.parametrize("micro,aux,branch,aw", [(1, "exact", "recompute", 1.0), (2, "exact", "recompute", 1.0), (6, "exact", "recompute", 1.0),
                                                  (4, "exact", "checkpoint", 1.0), (2, "exact", "recompute", 3.0)])
def test_loss_gradient_and_optimizer_step_parity(tok, micro, aux, branch, aw):
    ctl = fresh_ctl(tok)
    r = V.parity(ctl, 6, 40, ctl.base.vocab_size, micro_bs=micro, aux_mode=aux, branch_mode=branch, answer_weight=aw)
    assert r["loss_abs_diff"] < 1e-5
    assert r["grad"]["rel_l2"] < 1e-5 and r["grad"]["cosine"] > 1 - 1e-8
    assert r["param_after_step_max_abs_diff"] < 5e-6
    assert r["update_rel_l2"] < 1e-3


def test_single_chunk_is_bitwise_identical(tok):
    ctl = fresh_ctl(tok)
    r = V.parity(ctl, 5, 36, ctl.base.vocab_size, micro_bs=5)
    assert r["loss_abs_diff"] == 0.0 and r["grad"]["max_abs_diff"] == 0.0 and r["param_after_step_max_abs_diff"] == 0.0


def test_local_aux_mode_is_close_but_documented_as_not_exact(tok):
    ctl = fresh_ctl(tok)
    exact = V.parity(ctl, 6, 40, ctl.base.vocab_size, micro_bs=2, aux_mode="exact")
    local = V.parity(ctl, 6, 40, ctl.base.vocab_size, micro_bs=2, aux_mode="local")
    assert local["grad"]["rel_l2"] < 1e-3
    assert local["grad"]["rel_l2"] > exact["grad"]["rel_l2"]       # the approximation is real and measurable, which is why exact is the default


def test_trainer_matches_reference_over_real_steps_and_keeps_frozen_state(tok):
    ev = V2.generate_tasks(64)
    train = T.generate(60, 3, exclude_sources=T.sources(ev))
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=64 + 192)
    outs = []
    for micro in (0, 2):
        torch.manual_seed(0)
        ctl = fresh_ctl(tok, seed=3, max_len=256)
        V.make_trainable(ctl)
        frozen = {k: v.clone() for k, v in ctl.named_buffers()}
        tr = (C.ControlTrainer(ctl, enc, bs=4, seed=3, choice_aux=0.5, lr=5e-4) if micro == 0
              else LM.LowMemTrainer(ctl, enc, bs=4, seed=3, choice_aux=0.5, lr=5e-4, micro_bs=micro))
        rng = random.Random(1)
        losses = [tr.step([train[rng.randrange(len(train))] for _ in range(4)], 6) for _ in range(3)]
        assert all(torch.equal(v, dict(ctl.named_buffers())[k]) for k, v in frozen.items())
        outs.append((losses, torch.cat([p.detach().reshape(-1) for p in ctl.parameters()])))
    assert max(abs(a - b) for a, b in zip(outs[0][0], outs[1][0])) < 1e-4
    assert (outs[0][1] - outs[1][1]).abs().max() < 1e-4


def test_lowmem_trainer_rejects_pcgrad(tok):
    ctl = fresh_ctl(tok)
    enc = C.ControlEncoder(tok, "digit", "letter")
    with pytest.raises(ValueError):
        LM.LowMemTrainer(ctl, enc, pcgrad_groups=2)


# ------------------------------------------------------------------ expanded stand-in: all 27 bank and 56 block classes at reduced scale
@pytest.fixture(scope="module")
def expanded():
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    model, _ = build_bench_model(scale=0.05, max_seq_len=256)
    return model


def test_expanded_model_has_every_block_class_and_all_are_covered(expanded):
    classes = {type(b).__name__ for b in LM.peer_branches(expanded)}
    assert {"HeterogeneousPeerBranch", "LinearSliceBranch", "SiTUBranch"} <= classes
    assert LM.enable(expanded, "recompute") == len(LM.peer_branches(expanded))
    LM.disable(expanded)


@pytest.mark.parametrize("micro", [2, 4])
def test_parity_on_the_expanded_model(expanded, micro):
    ctl = M.ControlLM(expanded, ())
    r = V.parity(ctl, 4, 48, expanded.vocab_size, micro_bs=micro)
    assert r["grad"]["rel_l2"] < 1e-5 and r["loss_abs_diff"] < 1e-5
    if micro == 4:
        assert r["grad"]["max_abs_diff"] == 0.0 and r["param_after_step_max_abs_diff"] == 0.0


def test_run_job_with_the_low_memory_step_matches_the_reference_run(expanded, tok):
    from vincent.learning_control import native_job as N
    cfg = {"seed": 0, "steps": 3, "bs": 2, "lr": 1e-3, "n_train": 24, "eval_tasks": 8, "log_every": 1}
    ref = N.run_job(expanded, tok, cfg, deadline=None)
    low = N.run_job(expanded, tok, dict(cfg, micro_bs=2), deadline=None)
    assert low["status"] == "COMPLETE" and low["frozen_unchanged"] and low["trainable_restored"]
    assert not any("forward" in b.__dict__ for b in LM.peer_branches(expanded))        # the job leaves the model as it found it
    for arm in ("control", "choice_aux"):
        assert ref["arms"][arm]["final"]["trace"]["response_ce"] == low["arms"][arm]["final"]["trace"]["response_ce"]
        assert ref["arms"][arm]["loss_last"] == low["arms"][arm]["loss_last"]
