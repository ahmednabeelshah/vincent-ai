"""Dual-GPU hardware detection, profile invariants, receipts and selection (CPU only, injected hardware facts).

No test here claims anything about real hardware: facts are synthetic and say so (hardware.fake_facts).
"""
import copy
import json
import time

import pytest
import yaml

from vincent.gpu_readiness import hardware as HW
from vincent.gpu_readiness import profiles as P
from vincent.gpu_readiness import receipts as RC

RTX = ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 95.59, (12, 0))
RTX_MAXQ = ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 95.59, (12, 0))
A10G = ("NVIDIA A10G", 22.06, (8, 6))
ADA = ("NVIDIA RTX 6000 Ada Generation", 47.99, (8, 9))


def facts(spec, **kw):
    return HW.fake_facts(*spec, **kw)


# ================================================================== detection / classification
def test_classification_uses_name_capability_and_memory_together():
    assert HW.classify(facts(RTX))["class"] == "rtx_pro_6000_blackwell"
    assert HW.classify(facts(RTX_MAXQ))["class"] == "rtx_pro_6000_blackwell"
    assert HW.classify(facts(A10G))["class"] == "a10g"
    ada = HW.classify(facts(ADA))
    assert ada["class"] == "rtx_6000_ada" and not ada["supported"]          # similar name, different card: refused
    wrong_mem = HW.classify(facts(("NVIDIA RTX PRO 6000 Blackwell", 47.9, (12, 0))))
    assert wrong_mem["class"] == "inconsistent" and "total memory" in wrong_mem["problems"][0]
    wrong_cc = HW.classify(facts(("NVIDIA A10G", 22.06, (8, 0))))
    assert wrong_cc["class"] == "inconsistent" and not wrong_cc.get("supported")
    unk = HW.classify(facts(("NVIDIA H100 80GB HBM3", 79.1, (9, 0))))
    assert unk["class"] == "unknown" and not unk["supported"]
    none = HW.classify(HW.HostFacts(cuda_available=False))
    assert none["class"] == "none" and not none["supported"]


def test_detect_merges_nvidia_smi_and_flags_disagreement():
    class P_:
        def __init__(self, out, rc=0):
            self.stdout, self.stderr, self.returncode = out, "", rc

    class Props:
        name, total_memory, major, minor = RTX[0], int(95.59 * HW.GiB), 12, 0

    class Cuda:
        is_available = staticmethod(lambda: True)
        device_count = staticmethod(lambda: 1)
        get_device_properties = staticmethod(lambda i: Props)
        get_arch_list = staticmethod(lambda: ["sm_90", "sm_120"])
        is_bf16_supported = staticmethod(lambda: True)

    class T:
        __version__ = "2.15.0"
        cuda = Cuda

        class version:
            cuda = "13.0"

    row = f"0, {RTX[0]}, GPU-abc, 97887, 580.65.06, 12.0, 00000000:01:00.0\n"
    f = HW.detect(T, smi_runner=lambda *a, **k: P_(row))
    assert not f.errors and f.gpus[0].driver == "580.65.06" and f.gpus[0].uuid == "GPU-abc"
    assert HW.classify(f)["supported"] and HW.fingerprint(f)["driver_major"] == "580"
    bad = HW.detect(T, smi_runner=lambda *a, **k: P_(row.replace("12.0", "8.9")))
    assert bad.errors and not HW.classify(bad)["supported"]                  # disagreement is never ignored
    failed = HW.detect(T, smi_runner=lambda *a, **k: P_("", rc=9))
    assert any("nvidia-smi" in e for e in failed.errors) and not HW.classify(failed)["supported"]
    with pytest.raises(ValueError):
        HW.parse_nvidia_smi("0, only, three\n")


def test_facts_roundtrip_through_json():
    f = facts(RTX, count=2)
    g = HW.facts_from_dict(json.loads(json.dumps(f.to_dict())))
    assert HW.classify(g) == HW.classify(f) and HW.fingerprint(g) == HW.fingerprint(f)


# ================================================================== profile invariants
def test_all_profiles_load_and_keep_the_locked_identity():
    for name in P.PROFILES:
        p = P.load_profile(name)
        ident = P.resolved_identity(p)
        assert ident["logical_parameters"] == 32762123264 and ident["lora_rank"] == 64
        assert ident["trainable_parameters"] == 536870912 and ident["quant_type"] == "nf4"
        assert ident["compute_dtype"] == "bfloat16" and ident["seq_len"] == 1024 and ident["micro_batch"] == 1


def test_a10g_recipe_file_is_unchanged_and_used_verbatim():
    from vincent.quant.training import a10g_offload_spec as S
    recipe = yaml.safe_load((P.ROOT / "configs/quant_a10g_32b_v7_quality.yaml").read_text())
    assert recipe["locked"] == S.LOCKED
    for name in P.PROFILES:
        assert P.load_profile(name)["recipe"] == "configs/quant_a10g_32b_v7_quality.yaml"


def _raw(name):
    return yaml.safe_load((P.PROFILE_DIR / f"{name}.yaml").read_text())


@pytest.mark.parametrize("mutate,match", [
    (lambda p: p.update(lora={"rank": 32}), "lora differs"),
    (lambda p: p.update(lora_r=16), "may not be set"),
    (lambda p: p["limits"].update(rank=8), "may not be set"),
    (lambda p: p["limits"].update(micro_batch=4), "micro_batch"),
    (lambda p: p["limits"].update(seq_len=4096), "seq_len"),
    (lambda p: p["limits"].update(vram_stop_fraction=0.95), "vram_stop_fraction"),
    (lambda p: p["placement"].update(optimizer="paged_adamw_8bit"), "placement.optimizer"),
    (lambda p: p["placement"].update(endpoints="bf16_gpu"), "placement.endpoints"),
    (lambda p: p.update(base_model="Qwen/Qwen3-8B"), "base_model differs"),
    (lambda p: p.update(platform="a10g"), "does not own"),
    (lambda p: p["ladder"][1].update(seq_len=1536), "increase"),
    (lambda p: p["ladder"][0]["rollback"].update(nonfinite=False), "rollback"),
])
def test_profile_invariant_violations_are_refused(mutate, match):
    p = copy.deepcopy(_raw("rtx6000_optimized"))
    mutate(p)
    with pytest.raises(P.ProfileError, match=match):
        P.check_invariants(p)


def test_a10g_profile_cannot_take_optimized_placement():
    p = copy.deepcopy(_raw("a10g_v7"))
    p["placement"]["endpoints"] = "gpu_fp32"
    with pytest.raises(P.ProfileError, match="validated offload placement"):
        P.check_invariants(p)


def test_conservative_rtx_placement_equals_a10g():
    a, c = P.load_profile("a10g_v7"), P.load_profile("rtx6000_conservative")
    assert a["placement"] == c["placement"] and a["limits"] == c["limits"] and a["runtime"] == c["runtime"]


def test_memory_estimates_are_labelled_and_ordered():
    a = P.estimate_memory(P.load_profile("a10g_v7"), total_gib=22.06)
    o = P.load_profile("rtx6000_optimized")
    e1, e4 = P.estimate_memory(o, total_gib=95.59), P.estimate_memory(o, 4096, total_gib=95.59)
    assert a["kind"] == e1["kind"] == "ESTIMATE"
    assert e1["estimated_peak_allocated_gib"] - a["estimated_peak_allocated_gib"] == pytest.approx(
        2.898 + 6.0 + (e1["terms_gib"]["one_step_activations_and_transients"]
                       - a["terms_gib"]["one_step_activations_and_transients"]), abs=0.01)
    assert e4["estimated_peak_allocated_gib"] > e1["estimated_peak_allocated_gib"]
    assert e4["estimated_headroom_gib"] > 0 and e1["limit_gib"] == pytest.approx(0.85 * 95.59, abs=1e-3)


# ================================================================== receipts
def test_receipt_digest_fingerprint_code_and_age():
    fp = HW.fingerprint(facts(RTX))
    now = 1_800_000_000.0
    r = RC.make("stress", "rtx6000_conservative", fp, {"peak_reserved_bytes": 1}, passed=True, code="c1", now=now)
    kw = dict(kind="stress", profile="rtx6000_conservative", fingerprint=fp, code="c1", now=now + 3600)
    assert RC.verify(r, **kw) == []
    assert "digest" in RC.verify(dict(r, passed=True, measured={"peak_reserved_bytes": 0}), **kw)[0]
    assert any("fingerprint" in x for x in RC.verify(r, **dict(kw, fingerprint=HW.fingerprint(facts(A10G)))))
    assert any("code changed" in x for x in RC.verify(r, **dict(kw, code="c2")))
    assert any("stale" in x for x in RC.verify(r, **dict(kw, now=now + 15 * 86400)))
    failed = RC.make("stress", "rtx6000_conservative", fp, {}, passed=False, code="c1", now=now)
    assert any("did not pass" in x for x in RC.verify(failed, **kw))
    with pytest.raises(ValueError):
        RC.make("vibes", "x", fp, {}, passed=True)


def test_code_digest_changes_with_runtime_source(tmp_path):
    (tmp_path / "a.py").write_text("x = 1")
    d1 = RC.code_digest(["a.py"], tmp_path)
    (tmp_path / "a.py").write_text("x = 2")
    assert RC.code_digest(["a.py"], tmp_path) != d1


# ================================================================== selection
def _store(tmp_path, f, *kinds, code="c", now=None, passed=True):
    s = RC.ReceiptStore(tmp_path / "receipts")
    fp = HW.fingerprint(f)
    for kind, prof in kinds:
        measured = {"placement": OPT_PLACEMENT} if kind == "equivalence" else {}
        s.add(RC.make(kind, prof, fp, measured, passed=passed, code=code, now=now or time.time()))
    return s


OPT_PLACEMENT = {"endpoints": "gpu_embed_cpu_head", "optimizer": "gpu_fp32_adamw", "activation_offload": False}


def test_select_auto_picks_by_detected_hardware():
    r = P.select(facts(RTX))
    assert r["allowed"] and r["profile"] == "rtx6000_conservative" and not r["fallback"]
    a = P.select(facts(A10G))
    assert a["allowed"] and a["profile"] == "a10g_v7"
    assert not P.select(facts(ADA))["allowed"] and not P.select(HW.HostFacts(False))["allowed"]


def test_optimized_needs_both_receipts_else_conservative_with_reason(tmp_path):
    f = facts(RTX)
    only_stress = _store(tmp_path, f, ("stress", "rtx6000_conservative"))
    r = P.select(f, mode="optimized", store=only_stress, code="c")
    assert r["profile"] == "rtx6000_conservative" and "equivalence:rtx6000_optimized" in r["reasons"][0]
    both = _store(tmp_path, f, ("stress", "rtx6000_conservative"), ("equivalence", "rtx6000_optimized"))
    assert P.select(f, mode="optimized", store=both, code="c")["profile"] == "rtx6000_optimized"
    # receipts from another driver line / torch build do not carry over
    other = HW.fake_facts(*RTX, driver="575.1.1")
    assert P.select(other, mode="optimized", store=both, code="c")["profile"] == "rtx6000_conservative"
    # a runtime code change invalidates them
    assert P.select(f, mode="optimized", store=both, code="changed")["profile"] == "rtx6000_conservative"


@pytest.mark.parametrize("measured", [
    {},                                                                              # no placement recorded
    {"placement": dict(OPT_PLACEMENT, endpoints="gpu_fp32")},                        # head-on-GPU: failed on the GPU
    {"placement": dict(OPT_PLACEMENT, activation_offload=True)},                     # readiness offload-on config
    {"placement": dict(OPT_PLACEMENT, optimizer="cpu_fp32_adamw")},
])
def test_equivalence_receipt_counts_only_for_the_training_placement(tmp_path, measured):
    f = facts(RTX)
    s = _store(tmp_path, f, ("stress", "rtx6000_conservative"))
    s.add(RC.make("equivalence", "rtx6000_optimized", HW.fingerprint(f), measured, passed=True, code="c"))
    r = P.select(f, mode="optimized", store=s, code="c")
    assert r["profile"] == "rtx6000_conservative" and "equivalence:rtx6000_optimized" in r["reasons"][0]
    s.add(RC.make("equivalence", "rtx6000_optimized", HW.fingerprint(f), {"placement": OPT_PLACEMENT}, passed=True,
                  code="c"))
    assert P.select(f, mode="optimized", store=s, code="c")["profile"] == "rtx6000_optimized"


def test_optimized_profile_keeps_the_head_on_the_validated_cpu_route():
    o = P.load_profile("rtx6000_optimized")
    assert o["placement"]["endpoints"] == "gpu_embed_cpu_head" and o["placement"]["activation_offload"] is False
    assert o["equivalence"] == {"max_relative_l2": 1.0e-3, "control_multiplier": 4.0, "max_loss_abs_diff": 1.0e-4}
    assert "fp32_endpoints_on_gpu" not in P.estimate_memory(o)["terms_gib"]


def test_a10g_fallback_only_when_authorized():
    f = facts(A10G)
    r = P.select(f, request="rtx6000")
    assert not r["allowed"] and "fallback not authorized" in r["reasons"][0]
    ok = P.select(f, request="rtx6000", allow_a10g_fallback=True)
    assert ok["allowed"] and ok["fallback"] and ok["profile"] == "a10g_v7"
    assert ok["identity"]["lora_rank"] == 64 and ok["identity"]["logical_parameters"] == 32762123264
    assert not P.select(facts(RTX), request="a10g")["allowed"]        # no silent cross-platform substitution


def test_full_training_requires_fresh_stress_receipt_on_both_platforms(tmp_path):
    for spec, prof in ((RTX, "rtx6000_conservative"), (A10G, "a10g_v7")):
        f = facts(spec)
        r = P.select(f, purpose="train", store=RC.ReceiptStore(tmp_path / "empty"), code="c")
        assert not r["allowed"] and "fresh passing stress receipt" in r["reasons"][-1]
        old = _store(tmp_path / prof, f, ("stress", prof), now=time.time() - 30 * 86400)
        assert not P.select(f, purpose="train", store=old, code="c")["allowed"]
        fresh = _store(tmp_path / (prof + "f"), f, ("stress", prof))
        ok = P.select(f, purpose="train", store=fresh, code="c")
        assert ok["allowed"] and ok["profile"] == prof and ok["stress_receipt"]


def test_failed_stress_receipt_never_authorizes_training(tmp_path):
    f = facts(RTX)
    s = _store(tmp_path, f, ("stress", "rtx6000_conservative"), passed=False)
    assert not P.select(f, purpose="train", store=s, code="c")["allowed"]
