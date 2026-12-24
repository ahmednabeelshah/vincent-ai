"""Bridge folding is exact: FP64 logits, loss, every parameter gradient and the optimizer step match the unfolded model on the full topology
(27 banks, 56 blocks, every block class). Checkpoint state is unchanged, stale folds are refused or rebuilt, unknown blocks fail closed."""
import pytest
import torch

from experiments.v9b_r3.cpu_inference_bench import build_bench_model
from vincent.neural_fusion import bridge_fold as BF
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch

torch.set_num_threads(2)
VOCAB = 64


def model(dtype=torch.float64, seed=5):
    m, _ = build_bench_model(scale=0.03, seed=seed, vocab_size=VOCAB, max_seq_len=64)
    m = m.to(dtype)
    m.train().requires_grad_(True)
    return m


def batch(seed=0, rows=3, width=24):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, VOCAB, (rows, width), generator=g)
    return x, x.clone()


def run(m, folder=None, micro=1, seed=0, omit=None):
    m.zero_grad(set_to_none=True)
    x, y = batch(seed)
    total, logits = 0.0, []
    for i in range(0, x.shape[0], micro):
        out = m(x[i:i + micro], labels=y[i:i + micro], omit_peer=omit)
        out["loss"].backward()
        total += float(out["loss"].detach())
        logits.append(out["logits"].detach())
    if folder is not None:
        folder.unfold()
    return total, torch.cat(logits), {n: (None if p.grad is None else p.grad.clone()) for n, p in m.named_parameters()}


def assert_close(a, b, rtol, atol=0.0):
    assert a[1].shape == b[1].shape
    torch.testing.assert_close(a[1], b[1], rtol=rtol, atol=rtol)
    assert abs(a[0] - b[0]) <= rtol * max(1.0, abs(a[0]))
    assert set(a[2]) == set(b[2])
    for name, g in a[2].items():
        h = b[2][name]
        assert (g is None) == (h is None), name
        if g is not None:
            assert float((g - h).norm()) <= rtol * float(g.norm()) + atol, name


def test_every_block_class_is_present_and_folded():
    m = model()
    kinds = [BF.branch_kind(b) for b in m.modules() if isinstance(b, HeterogeneousPeerBranch)]
    assert len(kinds) == 83 and set(kinds) == {"situ", "swiglu", "matrix_proj", "slice", "norm_spectral"}
    f = BF.BridgeFolder(m)
    assert len(f.entries) == 83 - kinds.count("norm_spectral")


@pytest.mark.parametrize("micro", [1, 3])
def test_fp64_outputs_and_every_gradient_match(micro):
    m = model()
    ref = run(m, micro=micro)
    f = BF.BridgeFolder(m)
    assert_close(ref, run(m, f, micro=micro), 1e-9, 1e-14)
    bridges = [n for n in ref[2] if "bridge" in n]
    assert len(bridges) == 166 and all(ref[2][n] is not None for n in bridges)
    f.close()
    assert_close(ref, run(m, micro=micro), 0.0)


def test_omitted_peer_and_activation_checkpoint_match():
    m = model()
    omit = m.peer_ids[0]
    ref = run(m, omit=omit)
    f = BF.BridgeFolder(m, activation_checkpoint=True)
    assert_close(ref, run(m, f, omit=omit), 1e-9, 1e-14)


def test_optimizer_trajectory_and_checkpoint_state_match():
    ref_m, fold_m = model(), model()
    f = BF.BridgeFolder(fold_m)
    opts = [torch.optim.AdamW(mm.parameters(), lr=3e-3, weight_decay=0.01) for mm in (ref_m, fold_m)]
    for step in range(4):
        a, b = run(ref_m, seed=step), run(fold_m, f, seed=step)          # the fold must follow the updated weights every step
        assert_close(a, b, 1e-8, 1e-13)
        for mm, o in zip((ref_m, fold_m), opts):
            torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
            o.step()
    sa, sb = ref_m.state_dict(), fold_m.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        if sa[k].dtype == torch.int8:
            assert torch.equal(sa[k], sb[k]), k
        else:
            torch.testing.assert_close(sa[k], sb[k], rtol=1e-8, atol=1e-11)


def test_cache_follows_weight_changes_and_refuses_pending_gradients():
    m = model()
    f = BF.BridgeFolder(m)
    x, y = batch()
    with torch.no_grad():
        first = m(x)["logits"]
        block = next(e.branch for e in f.entries if e.kind == "swiglu")
        block.in_bridge.weight.mul_(1.5)
        changed = m(x)["logits"]
        f.close()
        assert torch.allclose(changed, m(x)["logits"], rtol=1e-9, atol=1e-9) and not torch.allclose(first, changed)
    f = BF.BridgeFolder(m)
    m(x, labels=y)["loss"].backward()
    with torch.no_grad():
        next(e.branch for e in f.entries if e.kind == "slice").out_bridge.weight.add_(0.1)
    with pytest.raises(RuntimeError):
        f.unfold()
    with pytest.raises(RuntimeError):
        m(x)


def test_frozen_bridges_get_no_gradient_and_unknown_blocks_fail_closed():
    m = model()
    frozen = next(b for b in m.modules() if isinstance(b, HeterogeneousPeerBranch) and BF.branch_kind(b) == "situ")
    frozen.in_bridge.weight.requires_grad_(False)
    ref = run(m)
    f = BF.BridgeFolder(m)
    got = run(m, f)
    assert frozen.in_bridge.weight.grad is None
    assert_close(ref, got, 1e-9, 1e-14)
    f.close()
    next(b for b in m.modules() if isinstance(b, HeterogeneousPeerBranch) and b.kind == "matrix_proj").kind = "mystery"
    with pytest.raises(ValueError):
        BF.BridgeFolder(m)
    assert not any("forward" in b.__dict__ for b in m.modules() if isinstance(b, HeterogeneousPeerBranch))


def test_fp32_gradients_stay_within_rounding():
    m = model(torch.float32)
    ref = run(m)
    f = BF.BridgeFolder(m)
    got = run(m, f)
    torch.testing.assert_close(ref[1], got[1], rtol=1e-4, atol=1e-4)
    worst = max(float((g - got[2][n]).norm() / g.norm().clamp_min(1e-12)) for n, g in ref[2].items() if g is not None and float(g.norm()) > 1e-8)
    assert worst < 2e-3


@pytest.mark.parametrize("micro", [2, 4])
def test_folded_trainer_follows_the_reference_low_memory_trainer(micro):
    from vincent.learning_control import folded, lowmem as LM, lowmem_verify as V, mechanisms as M
    x, y, w, lp, letters = V.make_batch(4, 32, VOCAB, seed=1)
    states, losses = [], []
    for cls, extra in ((LM.LowMemTrainer, {"branch_mode": "off"}), (folded.FoldedTrainer, {})):
        base, _ = build_bench_model(scale=0.03, seed=5, vocab_size=VOCAB, max_seq_len=64)
        ctl = M.ControlLM(base.double(), ())
        V.make_trainable(ctl)
        tr = cls(ctl, V.FakeEnc(x, y, w.double(), lp, letters), micro_bs=micro, bs=4, lr=3e-3, seed=0, **extra)
        losses.append([tr.step([{"family": "a"}] * 4, 10) for _ in range(3)])
        states.append(ctl.state_dict())
    assert losses[0] == pytest.approx(losses[1], rel=1e-6)
    for k in states[0]:
        if states[0][k].is_floating_point():
            torch.testing.assert_close(states[0][k], states[1][k], rtol=1e-5, atol=1e-7)


def test_read_only_parity_runner_on_the_fixture():
    from vincent.learning_control import fold_parity as FP
    from vincent.learning_core.run_arm import get_tokenizer
    tok = get_tokenizer()
    m, _ = build_bench_model(scale=0.03, seed=5, vocab_size=tok.vocab_size, max_seq_len=256)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    out = FP.run_parity(m, tok, {"seed": 0, "lr": 2e-3, "max_len": 192, "micro_bs": 2, "batches": [2, 4], "timed_steps": 1})
    assert out["exact"] and out["state_keys_unchanged"] and out["frozen_unchanged"] and out["parameters_restored"], out
    assert not any("forward" in b.__dict__ for b in m.modules() if isinstance(b, HeterogeneousPeerBranch))
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_persistent_compiled_artifact_cache_is_opt_in_and_reused(tmp_path):
    from unittest.mock import patch
    from vincent.neural_fusion.compiled_artifact_store import CompiledArtifactStore
    m = model()
    x, _ = batch()
    store = CompiledArtifactStore(tmp_path / "fold-cache")
    # Default mode remains memory-only and creates no persistent files.
    default_folder = BF.BridgeFolder(m)
    with torch.no_grad():
        m(x)
    default_folder.close()
    assert list((tmp_path / "fold-cache").glob("*.vca")) == []

    first = BF.BridgeFolder(m, artifact_store=store)
    with torch.no_grad():
        m(x)
    first.close()
    saved = list((tmp_path / "fold-cache").glob("*.vca"))
    assert len(saved) == len(first.entries)

    second = BF.BridgeFolder(m, artifact_store=store)
    with patch.object(second, "_fold", side_effect=AssertionError("persistent cache miss")):
        with torch.no_grad():
            m(x)
    second.close()

    # Mutating an input tensor changes its content key and forces a fresh compiled artifact.
    branch = next(e.branch for e in second.entries if e.kind == "swiglu")
    with torch.no_grad():
        branch.in_bridge.weight.add_(0.125)
    third = BF.BridgeFolder(m, artifact_store=store)
    with torch.no_grad():
        m(x)
    third.close()
    assert len(list((tmp_path / "fold-cache").glob("*.vca"))) > len(saved)


@pytest.mark.parametrize("dtype,rtol,atol", [
    (torch.float32, 2e-6, 2e-7),
    (torch.float64, 2e-12, 2e-13),
])
def test_persistent_cold_vs_warm_training_parity_and_optimizer_step(tmp_path, dtype, rtol, atol):
    from unittest.mock import patch
    from vincent.neural_fusion.compiled_artifact_store import CompiledArtifactStore

    cold_model, warm_model = model(dtype, seed=31), model(dtype, seed=31)
    # Exercise distinct branch types and asymmetric requires_grad states. The
    # slice's folded matrix must require gradients when either bridge is trainable.
    for current in (cold_model, warm_model):
        branches = [b for b in current.modules() if isinstance(b, HeterogeneousPeerBranch)]
        slice_branch = next(b for b in branches if BF.branch_kind(b) == "slice")
        matrix_branch = next(b for b in branches if BF.branch_kind(b) == "matrix_proj")
        slice_branch.in_bridge.weight.requires_grad_(False)
        slice_branch.out_bridge.weight.requires_grad_(True)
        matrix_branch.in_bridge.weight.requires_grad_(True)
        matrix_branch.out_bridge.weight.requires_grad_(False)

    store = CompiledArtifactStore(tmp_path / dtype.__str__().replace("torch.", ""))
    cold_folder = BF.BridgeFolder(cold_model, artifact_store=store)
    warm_folder = BF.BridgeFolder(warm_model, artifact_store=store)
    x, _ = batch(seed=12)

    # The cold pass materializes all cache entries. The warm model must read
    # those entries without invoking its own folding implementation.
    with torch.no_grad():
        cold_model(x)
    warm_slice = next(e for e in warm_folder.entries if e.kind == "slice")
    assert not warm_slice.branch.in_bridge.weight.requires_grad
    assert warm_slice.branch.out_bridge.weight.requires_grad
    with patch.object(warm_folder, "_fold", side_effect=AssertionError("warm cache unexpectedly missed")):
        with torch.no_grad():
            warm_model(x)

    cold_optimizer = torch.optim.AdamW(cold_model.parameters(), lr=1e-3, weight_decay=0.01)
    warm_optimizer = torch.optim.AdamW(warm_model.parameters(), lr=1e-3, weight_decay=0.01)
    for step in range(2):
        cold_result = run(cold_model, cold_folder, seed=step + 20)
        warm_result = run(warm_model, warm_folder, seed=step + 20)
        torch.testing.assert_close(cold_result[1], warm_result[1], rtol=rtol, atol=atol)
        assert abs(cold_result[0] - warm_result[0]) <= rtol * max(1.0, abs(cold_result[0]))
        assert cold_result[2].keys() == warm_result[2].keys()
        for name, cold_grad in cold_result[2].items():
            warm_grad = warm_result[2][name]
            assert (cold_grad is None) == (warm_grad is None), name
            if cold_grad is not None:
                torch.testing.assert_close(cold_grad, warm_grad, rtol=rtol, atol=atol, msg=lambda msg: f"{name}: {msg}")
        for optimizer, current in ((cold_optimizer, cold_model), (warm_optimizer, warm_model)):
            torch.nn.utils.clip_grad_norm_(current.parameters(), 1.0)
            optimizer.step()
        for name, cold_param in cold_model.named_parameters():
            torch.testing.assert_close(cold_param, dict(warm_model.named_parameters())[name], rtol=rtol, atol=atol, msg=lambda msg: f"{name}: {msg}")

    cold_folder.close()
    warm_folder.close()
    store.close()
