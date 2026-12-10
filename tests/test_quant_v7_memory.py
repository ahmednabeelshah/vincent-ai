"""vincent.quant.training.v7_memory / v7_data: the V7 memory changes on the V5 offload path. CPU only (tiny Qwen3).

Gradient equivalence: every V7 change that touches the training computation (activation offload of checkpointed layer
inputs with an RNG anchor, the layer profiler's hooks, phase cache releases) must leave the adapter gradients BITWISE
equal to the V5/V6 path, with LoRA dropout active. The allocator settings, the memory-fraction cap and the CUDA
probes are GPU-only and cannot change values; their pure parts (parsing, summaries, the V6 diagnosis) are tested here.
"""
import json
import os
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.quant.training import a10g_offload_spec as S  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402
from vincent.quant.training import v5_offload as V5  # noqa: E402
from vincent.quant.training import v7_data as VD  # noqa: E402
from vincent.quant.training import v7_memory as V7  # noqa: E402

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
RANK, ALPHA = 4, 8


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_v7"), layers=3)


def _prepared(tiny, tmp_path, cls=V7.V7MemoryRuntime, dropout=0.1, **kw):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    base = AutoModelForCausalLM.from_pretrained(tiny, attn_implementation="eager")
    base.is_loaded_in_4bit = True
    expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
    ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
    rec = {}
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    rt = cls(S.LOCKED, device="cpu", record=rec, max_seq=256, step_timeout_s=600, **kw)
    model, tok = rt.prepare(base, tok, dropout, expected=expected, rank=RANK, alpha=ALPHA,
                            endpoint_dtype=torch.float32, endpoint_parameters=ep, compute_dtype=torch.float32,
                            scratch=str(tmp_path))
    with torch.no_grad():                    # non-zero B: gradients reach A and depend on the dropout masks
        for i, (n, p) in enumerate(rt.named_params):
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)) * 0.05)
    return rt, model, tok, rec


def _packed(tok, n=5):
    enc = [D.encode_chat(tok, [{"role": "user", "content": f"{a}+{a + 7}=?"},
                               {"role": "assistant", "content": f"{a + a + 7}"}], 256) for a in range(1, n + 1)]
    return V5.pack_sequential(enc, 256)[0]


def _grads(rt, model, packed, seed=11):
    g, loss = V7.V7MemoryRuntime._gradients(rt, model, *packed, seed=seed)
    return g, loss


def _bitwise(a, b):
    assert set(a) == set(b)
    return all(torch.equal(a[k], b[k]) for k in a)


# ================================================================== gradient equivalence
def test_v7_gradients_bitwise_equal_to_v5_path_with_dropout(tiny, tmp_path):
    rt5, m5, tok, _ = _prepared(tiny, tmp_path / "a", cls=V5.V5OffloadRuntime)
    rt7, m7, _, rec = _prepared(tiny, tmp_path / "b")
    assert rec["activation_offload"]["modules"] == 3 and rec["activation_offload"]["rng_anchor"]
    pk = _packed(tok)
    assert len(set(pk[2])) > 1                                  # block-diagonal packing exercised
    g5, l5 = _grads(rt5, m5, pk)
    prof = V7.LayerMemoryProfiler(m7, rt7.peaks)               # profiler hooks active as in the stress stage
    g7, l7 = _grads(rt7, m7, pk)
    prof.close()
    assert l5 == l7 and _bitwise(g5, g7)
    assert rt7.offload_info["wrappers"][0].calls >= 1
    g7b, _ = _grads(rt7, m7, pk, seed=12)                       # the comparison is sensitive to the dropout masks
    assert not _bitwise(g7, g7b)


def test_checkpoint_recompute_preserves_dropout_rng(tiny, tmp_path):
    """Checkpointed (V5) vs not checkpointed: same gradients with dropout -> the recompute replays the same masks."""
    rt, model, tok, _ = _prepared(tiny, tmp_path, cls=V5.V5OffloadRuntime)
    pk = _packed(tok)
    g_ck, l_ck = _grads(rt, model, pk)
    base = model.get_base_model()
    base.gradient_checkpointing_disable()
    g_no, l_no = _grads(rt, model, pk)
    assert l_ck == l_no and _bitwise(g_ck, g_no)


def test_offload_wrapper_passes_host_copy_and_rng_anchor():
    seen = {}

    def inner(fn, *args):
        seen["args"] = args
        return fn(*args)

    w = V7.OffloadedCheckpoint(inner)
    h = torch.randn(1, 4, 8, requires_grad=True)
    out = w(lambda x, scale=1.0: x * scale, h)
    host, anchor = seen["args"][0], seen["args"][1]
    assert host.data_ptr() != h.data_ptr() and torch.equal(host, h)        # a copy, bit for bit
    assert anchor.numel() == 0 and anchor.device == h.device              # device RNG anchor
    out.sum().backward()
    assert torch.equal(h.grad, torch.ones_like(h))                       # gradient flows through both copies
    w.enabled = False
    w(lambda x: x, h)
    assert len(seen["args"]) == 1                                       # pass-through when disabled


def test_equivalence_check_passes_and_detects_a_wrong_recompute(tiny, tmp_path, monkeypatch):
    rt, model, tok, rec = _prepared(tiny, tmp_path)
    pk = _packed(tok)
    eq = rt.activation_offload_equivalence(model, *pk)
    assert eq["passed"] and eq["bitwise_equal"] and eq["control"]["bitwise_equal_tensors"] == eq["control"]["tensors"]
    assert rec["activation_offload_equivalence"] is eq

    # an offload whose recompute differs from its forward pass (what a lost device-RNG restore does to dropout
    # masks) must fail the check; the reference and control arms (offload disabled) are untouched
    def broken(self, fn, *args):
        if not self.enabled:
            return self.inner(fn, *args)
        return self.inner(lambda h, *r: fn(h + (1e-2 if V7._in_backward() else 0.0), *r), *args)

    monkeypatch.setattr(V7.OffloadedCheckpoint, "__call__", broken)
    bad = rt.activation_offload_equivalence(model, *pk)
    assert bad["control"]["relative_l2"] == 0 and bad["offload"]["loss_equal"]    # forward pass untouched ...
    assert not bad["passed"] and bad["offload"]["relative_l2"] > 0                # ... the gradients are not


def test_v7_stress_step_matches_v5_stress_step(tiny, tmp_path):
    """Full optimizer steps (CPU AdamW) on both paths from the same state: identical adapters afterwards."""
    rt5, m5, tok, _ = _prepared(tiny, tmp_path / "a", cls=V5.V5OffloadRuntime)
    rt7, m7, _, rec = _prepared(tiny, tmp_path / "b", dump_dir=str(tmp_path / "mem"))
    pk = _packed(tok)
    torch.manual_seed(5)
    s5 = rt5.stress(m5, pk, steps=2, lr=1e-3, weight_decay=0.01)
    torch.manual_seed(5)
    s7 = rt7.stress(m7, pk, steps=2, lr=1e-3, weight_decay=0.01)
    assert s5["passed"] and s7["passed"] and s5["eval_loss"] == s7["eval_loss"]
    assert [s["loss"] for s in s5["steps"]] == [s["loss"] for s in s7["steps"]]
    for (n5, p5), (n7, p7) in zip(rt5.named_params, rt7.named_params):
        assert n5 == n7 and torch.equal(p5, p7)
    prof = s7["layer_profile"]
    assert prof["cuda"] is False and prof["event_kinds"]["forward_start"] == 3 * 3      # 2 steps + eval, 3 layers
    assert prof["event_kinds"]["backward_start"] == prof["event_kinds"]["backward_end"] == 2 * 3
    phases = [p["phase"] for p in rec["memory_v7"]["phases"]]
    for ph in ("after_load_cache_release", "after_prepare_cache_release", "ready", "stress_start", "stress_step_0",
               "stress_step_1", "stress_end"):
        assert ph in phases, ph


# ================================================================== failure capture
def test_every_runtime_failure_is_captured_and_written(tiny, tmp_path):
    rt, model, tok, rec = _prepared(tiny, tmp_path, dump_dir=str(tmp_path / "mem"))
    ids, labels, seg = _packed(tok)
    no_sup = [V5.IGNORE] * len(labels)
    with pytest.raises(RuntimeError, match="no supervised tokens"):
        rt.stress(model, (ids, no_sup, seg), steps=1, lr=1e-3, weight_decay=0.0)
    caps = rec["memory_v7"]["failures"]
    assert len(caps) == 1                                     # captured once at the failing step, not per layer of code
    cap = caps[0]
    assert cap["stage"] == "train_step" and "no supervised tokens" in cap["error"] and cap["layer_events_tail"]
    assert Path(cap["file"]).is_file() and json.loads(Path(cap["file"]).read_text())["stage"] == "train_step"
    assert rec["stress_1024_partial"]["passed"] is False and rec["stress_1024_partial"]["failure"] is cap
    assert rt.opt is None                                      # optimizer released after a failed stress
    with pytest.raises(RuntimeError):
        rt.v5_eval_loss(model, ids, no_sup, seg)
    assert rec["memory_v7"]["failures"][-1]["stage"] == "eval_loss"


def test_failure_capture_survives_an_unwritable_dump_dir(tiny, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rt, model, tok, rec = _prepared(tiny, tmp_path, dump_dir=str(blocker / "sub"))
    ids, labels, seg = _packed(tok)
    with pytest.raises(RuntimeError, match="no supervised tokens"):          # the ORIGINAL error, not the dump's
        rt.v5_train_step(model, rt.v5_make_optimizer(model, 1e-3, 0.0), ids, [V5.IGNORE] * len(ids), seg)
    assert rec["memory_v7"]["failures"][-1]["file"].startswith("not written")


# ================================================================== pure measurement helpers
def test_parse_oom_message_from_torch_wording():
    msg = ("CUDA out of memory. Tried to allocate 250.00 MiB. GPU 0 has a total capacity of 22.06 GiB of which "
           "120.19 MiB is free. Including non-PyTorch memory, this process has 21.93 GiB memory in use. Of the "
           "allocated memory 18.80 GiB is allocated by PyTorch, and 1.04 GiB is reserved by PyTorch but unallocated.")
    p = V7.parse_oom_message(msg)
    assert p["is_oom"] and p["tried_to_allocate_bytes"] == 250 * 2 ** 20
    assert p["total_capacity_bytes"] == int(22.06 * 2 ** 30) and p["allocated_by_pytorch_bytes"] == int(18.80 * 2 ** 30)
    assert p["reserved_unallocated_bytes"] == int(1.04 * 2 ** 30) and p["device_free_bytes"] == int(120.19 * 2 ** 20)
    assert V7.parse_oom_message("reserved VRAM exceeds stop fraction") == {"is_oom": False}


def test_segment_summary_largest_free_block():
    snap = [{"total_size": 18 << 30, "allocated_size": 15 << 30, "is_expandable": False,
             "blocks": [{"size": 15 << 30, "state": "active_allocated"}, {"size": 1 << 30, "state": "inactive"},
                        {"size": 2 << 30, "state": "inactive"}]},
            {"total_size": 2 << 20, "allocated_size": 1 << 20, "is_expandable": True,
             "blocks": [{"size": 1 << 20, "state": "active_allocated"}, {"size": 1 << 20, "state": "inactive"}]}]
    s = V7.segment_summary(snap)
    assert s["segments"] == 2 and s["expandable_segments"] == 1 and s["largest_free_block_bytes"] == 2 << 30
    assert s["free_in_segments_bytes"] == (3 << 30) + (1 << 20) and s["largest_segments_bytes"][0] == 18 << 30


def test_configure_allocator_merges_and_refuses_conflicts():
    env = {}
    r = V7.configure_allocator(environ=env)
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True" and r["env_before"] is None
    env = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}
    V7.configure_allocator(environ=env)
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:512,expandable_segments:True"
    with pytest.raises(ValueError, match="differently"):
        V7.configure_allocator(environ={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"})


def test_v6_failure_diagnosis_from_the_owner_run_record():
    rec = json.loads((ROOT / V7.V6_FAILURE_RECORD).read_text())
    assert "@" not in json.dumps(rec)                                  # workspace user paths redacted
    d = V7.diagnose_v6_failure(rec["exit"])
    assert d["stress_measurement_recorded"] is False
    assert d["endpoint_blocks_not_returned"] is True                    # 2.898 GiB freed, 0 released
    assert d["endpoint_offload_freed_allocated_gib"] == pytest.approx(2 * 151936 * 5120 * 2 / 2 ** 30, abs=0.01)
    assert d["endpoint_offload_device_free_change_gib"] == pytest.approx(0.0, abs=1e-6)
    assert d["adapter_cached_unused_gib"] == pytest.approx(2.086, abs=0.001)
    assert d["adapter_reserved_headroom_to_limit_gib"] == pytest.approx(0.700, abs=0.001)
    assert d["estimated_peak_allocated_gib"] < d["limit_gib"] < d["estimated_peak_reserved_if_v6_cache_gap_persists_gib"]
    assert d["estimated_peak_allocated_with_offload_gib"] < d["estimated_peak_allocated_gib"]


def test_activation_estimate_terms():
    e0 = V7.activation_memory_estimate(1024)
    e1 = V7.activation_memory_estimate(1024, activation_offload=True)
    assert e0["checkpoint_boundaries_on_device_bytes"] == 64 * 1024 * 5120 * 2 == 640 * 2 ** 20
    assert e0["step_above_adapter_state_bytes"] - e1["step_above_adapter_state_bytes"] == 62 * 1024 * 5120 * 2
    assert e0["transients"]["nf4_dequantised_weight_bf16"] == 25600 * 5120 * 2
    nodrop = V7.activation_memory_estimate(1024, lora_dropout=0.0)
    assert nodrop["one_layer_terms"]["lora_dropout_masks"] == 0 < e0["one_layer_terms"]["lora_dropout_masks"]


# ================================================================== v7_data: length repair and write probe
def _row(i, fam, long=False):
    return {"id": f"r{i}", "family": fam, "messages": [{"role": "user", "content": "x" * (400 if long else 5)},
                                                      {"role": "assistant", "content": "y"}]}


def _enc(r):
    n = len(r["messages"][0]["content"])
    if n > 100:
        raise D.SequenceTooLong(f"{n} > 100")
    return n


def test_length_repair_drops_whole_rows_and_guards_full_training():
    rows = [_row(i, "a", long=i < 2) for i in range(20)] + [_row(100 + i, "b") for i in range(20)]
    kept, rep = VD.length_repair(rows, _enc, split="train")
    assert rep["dropped"] == 2 and rep["kept"] == 38 and rep["truncated"] == 0
    assert all(len(r["messages"][0]["content"]) == 5 for r in kept)             # nothing shortened
    ok = VD.check_length_repair(rep, full_training=True)                       # 5 % overall, family a 10 %
    assert ok["accepted"] and not ok["problems"]
    rows2 = [_row(i, "a", long=i < 8) for i in range(20)] + [_row(100 + i, "b") for i in range(20)]
    _, rep2 = VD.length_repair(rows2, _enc, split="train")                     # 20 % overall, family a 40 %
    with pytest.raises(VD.LengthRepairRefused, match="family 'a' loses"):
        VD.check_length_repair(rep2, full_training=True)
    stress = VD.check_length_repair(rep2, full_training=False)                 # stress-only: recorded, not refused
    assert stress["accepted"] and len(stress["problems"]) == 2


def test_length_repair_propagates_other_encoding_errors():
    def bad(r):
        raise D.ChatFormatError("broken row")
    with pytest.raises(D.ChatFormatError):
        VD.length_repair([_row(0, "a")], bad, split="train")


def test_write_probe_exercises_store_operations_and_cleans_up(tmp_path):
    r = VD.write_probe(tmp_path / "dest" / "nested")
    assert r["passed"] and set(r["steps_seconds"]) >= {"write_fsync_1MiB", "rename_directory", "delete"}
    assert list((tmp_path / "dest" / "nested").iterdir()) == []
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(OSError, match="mkdir_destination"):
        VD.write_probe(blocker / "dest")


def test_layer_profile_summary_on_synthetic_cuda_events():
    """The GPU summary arithmetic: forward peak over start, backward peak (incl. a recompute in between and the
    next layer's backward_start firing on the same tensor) over the backward start, and the overall peak interval."""
    prof = object.__new__(V7.LayerMemoryProfiler)
    prof.cuda = True
    G = 2 ** 30

    def ev(kind, layer, alloc, peak_a, peak_r):
        return {"step": 0, "kind": kind, "layer": layer, "allocated": alloc, "reserved": peak_r,
                "interval_peak_allocated": peak_a, "interval_peak_reserved": peak_r}

    prof.events = [ev("step_begin", -1, 17 * G, 17 * G, 18 * G),
                   ev("forward_start", 0, 17 * G, 17 * G, 18 * G),
                   ev("forward_end", 0, 17 * G + 10, 17 * G + 300, 18 * G),
                   ev("forward_start", 1, 17 * G + 10, 17 * G + 10, 18 * G),
                   ev("forward_end", 1, 17 * G + 20, 17 * G + 500, 18 * G),
                   ev("backward_start", 1, 17 * G + 30, 17 * G + 900, 19 * G),          # loss/head interval
                   ev("recompute_start", 1, 17 * G + 30, 17 * G + 40, 18 * G),
                   ev("recompute_end", 1, 17 * G + 60, 17 * G + 700, 18 * G),
                   ev("backward_start", 0, 17 * G + 50, 17 * G + 800, 18 * G),          # layer 1's backward
                   ev("backward_end", 1, 17 * G + 50, 17 * G + 50, 18 * G),
                   ev("backward_end", 0, 17 * G + 5, 17 * G + 600, 18 * G)]
    s = prof.summary()
    assert s["per_layer"]["0"]["forward_peak_over_start"] == 300
    assert s["per_layer"]["1"]["forward_peak_over_start"] == 490
    assert s["per_layer"]["1"]["backward_peak_over_start"] == 800 - 30          # max over the open interval
    assert s["per_layer"]["0"]["backward_peak_over_start"] == 600 - 50
    assert s["overall_peak_interval"]["after"]["kind"] == "forward_end"
    assert s["overall_peak_interval"]["before"] == {"step": 0, "kind": "backward_start", "layer": 1}
    assert s["max_backward_layer_peak_bytes"] == 770 and s["sum_forward_retained_bytes"] == 20


def test_activation_offload_requires_checkpointing_on_every_layer(tiny, tmp_path):
    rt, model, tok, _ = _prepared(tiny, tmp_path, activation_offload=False)
    model.get_base_model().gradient_checkpointing_disable()
    with pytest.raises(RuntimeError, match="gradient-checkpointed"):
        V7.install_activation_offload(model)


@pytest.mark.parametrize("mode", ["reentrant_offload", "non_reentrant_offload", "reentrant_no_offload", "no_checkpoint"])
def test_layer_memory_profiler_tracks_real_backward_across_checkpoint_modes(tiny, tmp_path, mode):
    """Real autograd backward detection (never fabricated from forward counts) across reentrant and non-reentrant
    gradient checkpointing, with and without activation offload, and without checkpointing."""
    use_offload = mode in ("reentrant_offload", "non_reentrant_offload")
    rt, model, tok, _ = _prepared(tiny, tmp_path / mode, activation_offload=False)
    base = model.get_base_model()
    if mode == "no_checkpoint":
        base.gradient_checkpointing_disable()
    else:
        use_reentrant = mode.startswith("reentrant")
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        if use_offload:
            rt.offload_info = V7.install_activation_offload(model)
    pk = _packed(tok)
    layers = V7.decoder_layers(model)
    orig_ckpt_fns = [getattr(layer, "_gradient_checkpointing_func", None) for layer in layers]

    # baseline gradients without profiler (dropout active)
    g_ref, l_ref = _grads(rt, model, pk, seed=19)

    prof = V7.LayerMemoryProfiler(model, rt.peaks)
    prof.begin_step(0)
    g_prof, l_prof = _grads(rt, model, pk, seed=19)
    assert l_prof == l_ref and _bitwise(g_prof, g_ref)                       # profiler preserves dropout RNG + gradients

    s0 = prof.summary()
    n = len(layers)
    assert s0["event_kinds"]["forward_start"] == s0["event_kinds"]["forward_end"] == n
    assert s0["event_kinds"]["backward_start"] == s0["event_kinds"]["backward_end"] == n
    if mode == "no_checkpoint":
        assert s0["event_kinds"].get("recompute_start", 0) == 0 and s0["event_kinds"].get("recompute_end", 0) == 0
    else:
        assert s0["event_kinds"].get("recompute_start", 0) == n and s0["event_kinds"].get("recompute_end", 0) == n
    # exact per-layer event ordering: backward_start < (recompute_start < recompute_end <) backward_end
    for i in range(n):
        pos = {e["kind"]: idx for idx, e in enumerate(prof.events) if e["step"] == 0 and e["layer"] == i}
        assert pos["forward_start"] < pos["forward_end"] < pos["backward_start"] < pos["backward_end"]
        if mode != "no_checkpoint":
            assert pos["backward_start"] < pos["recompute_start"] < pos["recompute_end"] < pos["backward_end"]

    # forward-only without .backward() (train mode) and no-grad eval must NOT emit backward events
    prof.begin_step("fwd_only")
    model.train()
    x, y, kw = rt._inputs(*pk)
    _ = rt._loss(model, x, y, kw)
    prof.begin_step("eval")
    rt.v5_eval_loss(model, *pk)
    s1 = prof.summary()
    assert s1["event_kinds"]["forward_start"] == s1["event_kinds"]["forward_end"] == 3 * n
    assert s1["event_kinds"]["backward_start"] == s1["event_kinds"]["backward_end"] == n

    prof.close()
    assert prof.handles == [] and prof._wrapped_ckpt == []
    for layer, orig in zip(layers, orig_ckpt_fns):
        assert getattr(layer, "_gradient_checkpointing_func", None) is orig
    rt.close()
