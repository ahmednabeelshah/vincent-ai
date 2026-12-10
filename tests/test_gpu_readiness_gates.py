"""The 15-gate staged GPU validation workflow, on CPU.

Three kinds of run are exercised:
  * the real host (no GPU here): gate 1 fails, nothing else runs;
  * unauthorized / rehearsal runs with synthetic facts: GPU gates never execute (probe functions are never called);
  * a SIMULATION: every gate's real code on a tiny random Qwen3 on the CPU with the GPU-only probes stubbed. Its
    receipts are marked simulation (never accepted as evidence) and its verdict is SIMULATED_READY, never READY.
None of these is a GPU measurement.
"""
import json
import os
import time
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")

from vincent.gpu_readiness import gates as G  # noqa: E402
from vincent.gpu_readiness import hardware as HW  # noqa: E402
from vincent.gpu_readiness import profiles as P  # noqa: E402
from vincent.gpu_readiness import receipts as RC  # noqa: E402

torch.set_num_threads(2)
RTX = ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 95.59, (12, 0))
A10G = ("NVIDIA A10G", 22.06, (8, 6))
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def weights_ok(ctx):
    a = ctx.profile["_locked"]["architecture"]
    return {"logical_parameters": ctx.profile["_locked"]["logical_parameters"], "tokenizer_has_chat_template": True,
            "config": {"num_hidden_layers": a["layers"], "hidden_size": a["hidden"],
                       "intermediate_size": a["intermediate"], "num_attention_heads": a["heads"],
                       "num_key_value_heads": a["kv_heads"], "head_dim": a["head_dim"], "vocab_size": a["vocab"]}}


def stub_probes(called=None, bf16_err=1e-3):
    def mark(name, val):
        def f(ctx):
            if called is not None:
                called.append(name)
            return val(ctx) if callable(val) else val
        return f
    return {"bf16": mark("bf16", {"relative_error": bf16_err}),
            "nf4": mark("nf4", {"version": "0.50.2", "relative_error": 2e-3, "input_grad_finite": True}),
            "memory": mark("memory", lambda ctx: {"free_bytes": int(ctx.decision["hardware"]["total_gib"] * 0.98 * G.GiB),
                                                  "total_bytes": int(ctx.decision["hardware"]["total_gib"] * G.GiB),
                                                  "host_available_bytes": 64 * G.GiB}),
            "weights": mark("weights", weights_ok)}


def tiny_loader(ctx):
    """Gate 9 stand-in: the same runtimes the real loader builds, over a tiny model on the CPU."""
    import tempfile
    from vincent.gpu_readiness.resident import ResidentRuntime
    from vincent.quant.training import a10g_offload_spec as S
    from vincent.quant.training.v7_memory import V7MemoryRuntime
    base = G.tiny_model("cpu", 3)
    expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
    ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
    common = dict(device="cpu", record={}, max_seq=256, step_timeout_s=600, activation_offload=True,
                  vram_stop_fraction=ctx.profile["limits"]["vram_stop_fraction"])
    if ctx.decision["platform"] == "rtx_pro_6000_blackwell":
        rt = ResidentRuntime(S.LOCKED, endpoints=P.load_profile("rtx6000_optimized")["placement"]["endpoints"],
                             optimizer="cpu_fp32_adamw", defer_move=True, **common)
    else:
        rt = V7MemoryRuntime(S.LOCKED, **common)
    scratch = tempfile.mkdtemp(prefix="gate9_")
    model, tok = rt.prepare(base, G._Tok(), 0.1, expected=expected, rank=4, alpha=8, endpoint_dtype=torch.float32,
                            endpoint_parameters=ep, compute_dtype=torch.float32, scratch=scratch)
    with torch.no_grad():
        for i, (n, p) in enumerate(rt.named_params):
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)) * 0.05)
    return rt, model, tok


def small_seq(ctx, n):
    """Ladder rungs and 1024-token stress scaled down 16x for the tiny model (same code path)."""
    return G.synthetic_packed(max(48, n // 16), 128, ctx.seed)


def ctx(tmp_path, spec=RTX, **kw):
    base = dict(ckpt_dest=str(tmp_path / "ckpt"), repo_commit=COMMIT, facts=HW.fake_facts(*spec), device="cpu",
                code="code-v1")
    base.update(kw)
    return G.Context(**base)


def auth(platform="rtx_pro_6000_blackwell", **kw):
    a = G.make_authorization(platform, COMMIT, phrase=G.GPU_PHRASE)
    a.update(kw)
    return a


def statuses(state):
    return {int(k): v["status"] for k, v in state["gates"].items()}


# ================================================================== the real host
def test_real_gpu_less_host_fails_gate_one_and_runs_nothing_else(tmp_path):
    c = G.Context(ckpt_dest=str(tmp_path), repo_commit=COMMIT, facts=HW.torch_facts())
    if c.facts.cuda_available:
        pytest.skip("this test asserts the CPU-only container's behaviour")
    st = G.run(c)
    s = statuses(st)
    assert s[1] == G.FAIL and all(s[n] == G.SKIPPED for n in range(2, 15)) and st["verdict"] == "FAIL"
    assert "no CUDA device" in st["gates"]["1"]["error"]
    assert not (tmp_path / "receipts").exists()


# ================================================================== authorization
def test_authorization_checks():
    ok = auth()
    assert G.check_authorization(ok, platform="rtx_pro_6000_blackwell", repo_commit=COMMIT) == []
    assert G.check_authorization(None, platform="a10g", repo_commit=COMMIT)
    assert "phrase" in G.check_authorization(auth(phrase="yes"), platform="rtx_pro_6000_blackwell",
                                             repo_commit=COMMIT)[0]
    assert "detected a10g" in G.check_authorization(ok, platform="a10g", repo_commit=COMMIT)[0]
    assert G.check_authorization(auth("any"), platform="a10g", repo_commit=COMMIT) == []
    assert "commit" in G.check_authorization(ok, platform="rtx_pro_6000_blackwell", repo_commit="f" * 40)[0]
    assert "expired" in G.check_authorization(ok, platform="rtx_pro_6000_blackwell", repo_commit=COMMIT,
                                              now=time.time() + 13 * 3600)[0]


def test_unauthorized_run_stops_at_the_first_gpu_gate_without_touching_it(tmp_path):
    called = []
    st = G.run(ctx(tmp_path, probes=stub_probes(called)))
    s = statuses(st)
    assert s[1] == s[2] == G.PASS and s[3] == G.BLOCKED and all(s[n] == G.SKIPPED for n in range(4, 15))
    assert st["verdict"] == "BLOCKED" and called == [] and st["ready_profiles"] == []
    assert "no GPU authorization" in st["gates"]["3"]["problems"][0]


def test_wrong_platform_authorization_blocks(tmp_path):
    st = G.run(ctx(tmp_path, spec=A10G, authorization=auth("rtx_pro_6000_blackwell"), probes=stub_probes()))
    assert statuses(st)[3] == G.BLOCKED and st["verdict"] == "BLOCKED"


# ================================================================== rehearsal
def test_rehearsal_runs_cpu_gates_for_real_and_never_gpu_gates(tmp_path):
    called = []
    st = G.run(ctx(tmp_path, mode="optimized", rehearsal=True, probes=stub_probes(called)))
    s = statuses(st)
    assert {s[n] for n in (1, 2, 6, 7, 8)} == {G.PASS}
    assert {s[n] for n in (3, 4, 5, 9, 10, 11, 12, 14)} == {G.REHEARSAL}
    assert s[13] == G.NA and st["verdict"] == "REHEARSAL_ONLY" and st["ready_profiles"] == []
    assert called == ["weights"]                          # only the non-GPU probe ran
    g8 = st["gates"]["8"]["result"]["profiles"]
    assert set(g8) == {"rtx6000_conservative", "rtx6000_optimized"} and all(v["changed_tensors"] for v in g8.values())
    assert not (tmp_path / "ckpt" / "receipts").exists()  # a rehearsal never writes evidence


# ================================================================== simulation of the authorized GPU path
def test_simulated_rtx_optimized_path_passes_all_gates_and_writes_marked_receipts(tmp_path):
    c = ctx(tmp_path, mode="optimized", simulation=True, authorization=auth(), probes=stub_probes(),
            loader=tiny_loader, sequence=small_seq)
    st = G.run(c)
    s = statuses(st)
    assert all(s[n] == G.PASS for n in range(1, 16)), {n: st["gates"][str(n)].get("error") for n in s}
    assert st["verdict"] == "SIMULATED_READY" and st["ready_profiles"] == ["rtx6000_conservative", "rtx6000_optimized"]
    g12 = st["gates"]["12"]["result"]
    assert [r["rung"] for r in g12["ladder"]] == ["seq_2048", "seq_4096"] and g12["max_stress_validated_seq_len"] == 4096
    g14 = st["gates"]["14"]["result"]
    assert g14["restored_bitwise"] and g14["resumed_step_bitwise"]
    rs = RC.ReceiptStore(tmp_path / "ckpt" / "receipts").all()
    kinds = sorted((r["kind"], r["profile"]) for r in rs)
    assert ("equivalence", "rtx6000_optimized") in kinds and ("stress", "rtx6000_conservative") in kinds
    assert ("stress", "rtx6000_optimized") in kinds and kinds.count(("ladder", "rtx6000_optimized")) == 2
    assert all(r["simulation"] for r in rs)
    eq = next(r for r in rs if r["kind"] == "equivalence")["measured"]         # measured as the training run places it
    assert eq["placement"] == {"endpoints": "gpu_embed_cpu_head", "optimizer": "gpu_fp32_adamw",
                               "activation_offload": False}
    assert eq["head_device"] == "cpu" and eq["bound_source"] == "absolute" and "noise_floor" in eq
    assert eq["resident"]["bitwise_equal_tensors"] == eq["resident"]["tensors"]
    # simulated receipts are never evidence ...
    store = RC.ReceiptStore(tmp_path / "ckpt" / "receipts")
    real = P.select(c.facts, mode="optimized", purpose="train", store=store, code="code-v1")
    assert not real["allowed"] and real["profile"] == "rtx6000_conservative"
    # ... unless explicitly accepted (tests only): then the receipt logic itself unlocks optimized training
    sim = P.select(c.facts, mode="optimized", purpose="train", store=store, code="code-v1", accept_simulated=True)
    assert sim["allowed"] and sim["profile"] == "rtx6000_optimized"
    assert json.loads((tmp_path / "ckpt" / "gpu_readiness_state.json").read_text())["verdict"] == "SIMULATED_READY"


def test_simulated_a10g_path_marks_optimized_gate_not_applicable(tmp_path):
    st = G.run(ctx(tmp_path, spec=A10G, mode="optimized", simulation=True, authorization=auth("a10g"),
                   probes=stub_probes(), loader=tiny_loader, sequence=small_seq))
    s = statuses(st)
    assert s[12] == G.NA and all(s[n] in G.OK_STATES for n in range(1, 15))
    assert st["verdict"] == "SIMULATED_READY" and st["ready_profiles"] == ["a10g_v7"]
    assert st["gates"]["1"]["result"]["reasons"]                     # explains that optimized is RTX-only


def test_a10g_fallback_requires_authorization_flag(tmp_path):
    st = G.run(ctx(tmp_path, spec=A10G, request="rtx6000", rehearsal=True, probes=stub_probes()))
    assert statuses(st)[1] == G.FAIL and "fallback not authorized" in st["gates"]["1"]["error"]
    ok = G.run(ctx(tmp_path / "b", spec=A10G, request="rtx6000", allow_a10g_fallback=True, rehearsal=True,
                   probes=stub_probes()))
    assert statuses(ok)[1] == G.PASS and ok["gates"]["1"]["result"]["fallback"]


# ================================================================== failures stop the workflow
def test_failing_gate_stops_everything_after_it(tmp_path):
    st = G.run(ctx(tmp_path, authorization=auth(), probes=stub_probes(bf16_err=0.5)))
    s = statuses(st)
    assert s[3] == G.FAIL and all(s[n] == G.SKIPPED for n in range(4, 15)) and st["verdict"] == "FAIL"
    assert st["first_unpassed_gate"].startswith("3:bf16")


def test_old_bitsandbytes_is_refused(tmp_path):
    p = stub_probes()
    p["nf4"] = lambda c: {"version": "0.45.0", "relative_error": 1e-3, "input_grad_finite": True}
    st = G.run(ctx(tmp_path, authorization=auth(), probes=p))
    assert statuses(st)[4] == G.FAIL and "0.50.2" in st["gates"]["4"]["error"]


def test_busy_gpu_fails_the_memory_gate(tmp_path):
    p = stub_probes()
    p["memory"] = lambda c: {"free_bytes": 10 * G.GiB, "total_bytes": int(95.59 * G.GiB),
                             "host_available_bytes": 64 * G.GiB}
    st = G.run(ctx(tmp_path, mode="optimized", authorization=auth(), probes=p))
    assert statuses(st)[5] == G.FAIL and "another process" in st["gates"]["5"]["error"]


def test_wrong_pinned_config_fails_gate_six(tmp_path):
    p = stub_probes()
    p["weights"] = lambda c: dict(weights_ok(c), logical_parameters=8_190_735_360)
    st = G.run(ctx(tmp_path, authorization=auth(), probes=p))
    assert statuses(st)[6] == G.FAIL and "32,762,123,264" in st["gates"]["6"]["error"]


def test_failed_placement_equivalence_disables_optimized(tmp_path, monkeypatch):
    from vincent.gpu_readiness import resident as R
    real = R.ResidentRuntime.placement_equivalence

    calls = []

    def failing(self, *a, **k):               # gate 8 (tiny model) passes; gate 10's live check fails
        calls.append(1)
        out = real(self, *a, **k)
        if len(calls) >= 2:
            out["passed"] = False
        return out

    monkeypatch.setattr(R.ResidentRuntime, "placement_equivalence", failing)
    c = ctx(tmp_path, mode="optimized", simulation=True, authorization=auth(), probes=stub_probes(),
            loader=tiny_loader, sequence=small_seq)
    st = G.run(c)
    assert statuses(st)[8] == G.PASS and statuses(st)[10] == G.FAIL and st["verdict"] == "FAIL"
    eq = [r for r in RC.ReceiptStore(tmp_path / "ckpt" / "receipts").all() if r["kind"] == "equivalence"]
    assert len(eq) == 1 and eq[0]["passed"] is False                       # the failure is recorded as evidence
    assert P.select(c.facts, mode="optimized", store=RC.ReceiptStore(tmp_path / "ckpt" / "receipts"),
                    code="code-v1", accept_simulated=True)["profile"] == "rtx6000_conservative"


def test_resume_reuses_only_model_free_gates_on_the_same_fingerprint(tmp_path):
    def broken_loader(c):
        raise RuntimeError("simulated load failure")
    c = ctx(tmp_path, simulation=True, authorization=auth(), probes=stub_probes(), loader=broken_loader,
            sequence=small_seq)
    st = G.run(c)
    assert statuses(st)[9] == G.FAIL
    st2 = G.run(ctx(tmp_path, simulation=True, authorization=auth(), probes=stub_probes(), loader=tiny_loader,
                    sequence=small_seq))
    assert all(st2["gates"][str(n)].get("reused") for n in range(3, 9))
    assert not st2["gates"]["9"].get("reused") and st2["verdict"] == "SIMULATED_READY"
    # another driver line: nothing is reused
    st3 = G.run(ctx(tmp_path, facts=HW.fake_facts(*RTX, driver="575.0.0"), simulation=True, authorization=auth(),
                    probes=stub_probes(), loader=tiny_loader, sequence=small_seq))
    assert not any(st3["gates"][str(n)].get("reused") for n in range(3, 9))


# ================================================================== pure ladder logic
@pytest.mark.parametrize("summary,reason", [
    ({"passed": True, "losses": [1.0, 0.9], "peak_reserved_fraction": 0.5, "tokens_per_second": 100}, None),
    ({"passed": True, "losses": [1.0, float("nan")], "peak_reserved_fraction": 0.5}, "nonfinite"),
    ({"passed": True, "losses": [1.0], "peak_reserved_fraction": 0.83}, "peak reserved fraction"),
    ({"passed": True, "losses": [1.0], "peak_reserved_fraction": 0.5, "tokens_per_second": 10}, "step time"),
    ({"passed": False, "error": "OutOfMemoryError: CUDA out of memory"}, "did not pass"),
])
def test_ladder_rollback_conditions(summary, reason):
    rung = P.load_profile("rtx6000_optimized")["ladder"][0]
    got = G.ladder_decision(rung, summary)
    assert (got is None) if reason is None else (reason in got)


# ================================================================== the Databricks notebook wrapper
def _notebook_cells():
    src = (G.P.ROOT / "notebooks" / "12_gpu_readiness.py").read_text()
    cells = src.split("# COMMAND ----------")
    return [c for c in cells if c.strip() and not all(
        line.startswith("# MAGIC") or line.startswith("# Databricks") or not line.strip() or line.startswith("#")
        for line in c.splitlines()) and "restartPython" not in c]


def test_notebook_runs_on_cpu_with_run_no_and_stops_at_gate_one(tmp_path, monkeypatch):
    if HW.torch_facts().cuda_available:
        pytest.skip("asserts the CPU-only container's behaviour")
    head = __import__("subprocess").run(["git", "-C", str(G.P.ROOT), "rev-parse", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    monkeypatch.setenv("CKPT_DEST", str(tmp_path / "dest"))
    monkeypatch.setenv("REPO_ROOT", str(G.P.ROOT))
    monkeypatch.setenv("REPO_COMMIT", head)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    ns = {"__name__": "__nb__"}
    for cell in _notebook_cells():
        exec(compile(cell, "12_gpu_readiness.py", "exec"), ns)
    st = ns["state"]
    assert st["verdict"] == "FAIL" and st["gates"]["1"]["status"] == G.FAIL
    assert ns["compact"]["gates"]["3"]["status"] == G.SKIPPED and Path(ns["report_path"]).is_file()
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"


def test_notebook_refuses_a_checkout_at_another_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("CKPT_DEST", str(tmp_path / "dest"))
    monkeypatch.setenv("REPO_ROOT", str(G.P.ROOT))
    monkeypatch.setenv("REPO_COMMIT", "f" * 40)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    with pytest.raises(SystemExit, match="refusing"):
        exec(compile(_notebook_cells()[0], "12_gpu_readiness.py", "exec"), {"__name__": "__nb__"})
