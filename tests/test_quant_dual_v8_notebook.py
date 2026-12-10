"""Dual-GPU V8 training notebook, CPU only.

The notebook's own hardware cell runs UNCHANGED against synthetic hardware facts (card detection, free VRAM and disk
are stubbed; the profile selection and receipt checks are the real code). Only the GPU NF4 32B load is replaced by a
tiny Qwen3 load, as in the V7 notebook tests. These tests prove selection, fallback, receipt enforcement, authorization
guards, DRY_RUN, runtime wiring and the unchanged V7 training path; they are not GPU measurements.
"""
import hashlib
import json
import os
import subprocess
import sys
import shutil
import time
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.gpu_readiness import hardware as HW  # noqa: E402
from vincent.gpu_readiness import receipts as RC  # noqa: E402
from vincent.quant.training import data as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/vincent_quant_32b_dual_v8.ipynb"
BUILDER = ROOT / "scripts/build_quant_dual_v8_notebook.py"
PHRASE = "I-AUTHORIZE-GPU-TRAINING"
CARDS = {"a10g": ("NVIDIA A10G", 22.06, (8, 6), 21.0),
         "rtx": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.5, (12, 0), 90.0)}

HW_PRELUDE = '''
import shutil as _sh, types as _ty
import torch as _t
_FAKE = GH.fake_facts(os.environ["FAKE_NAME"], float(os.environ["FAKE_GIB"]),
                      tuple(int(x) for x in os.environ["FAKE_CC"].split(".")), count=int(os.environ.get("FAKE_COUNT", "1")))
GH.detect = lambda *a, **k: _FAKE
_t.cuda.mem_get_info = lambda i=0: (int(float(os.environ["FAKE_FREE_GIB"]) * 2**30), int(float(os.environ["FAKE_GIB"]) * 2**30))
_sh.disk_usage = lambda p: _ty.SimpleNamespace(free=500 * 2**30, total=1000 * 2**30, used=0)
'''
CPU_RUNTIME = '''
# TEST-ONLY: the profile's runtime on CPU; only the GPU NF4 32B load is replaced by a tiny Qwen3 load.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
_TINY = os.environ["TINY_PATH"]
_ARCH = {"layers": 2, "hidden": 32, "intermediate": 64, "heads": 2, "kv_heads": 1, "head_dim": 16, "vocab": 0}
_orig_validate = SPEC.validate_peft_model
SPEC.validate_peft_model = lambda m: _orig_validate(m, arch=_ARCH, rank=4, alpha=8)
if go("runtime") and PROFILE is None:
    stop("no hardware profile was selected")
if go("runtime"):
    RT = GR.runtime_for_profile(PROFILE, SPEC.LOCKED, device="cpu", vram_stop_fraction=VRAM_STOP_FRACTION,
                                minutes_left=minutes_left, step_timeout_s=STEP_TIMEOUT_S, seed=SEED,
                                record=STATE["stages"], max_seq=SEQ_LEN, max_gen_seq=16384,
                                activation_offload=ACT_OFFLOAD, profile_layers=PROFILE_LAYERS,
                                memory_history_entries=MEMORY_HISTORY, allocator=STATE.get("allocator"),
                                dump_dir=str(AS.resolve_destination(CKPT_DEST) / "memory"),
                                **({"defer_move": True} if PROFILE["runtime"] == "resident" else {}))
    def v5_load_tokenizer(locked):
        return AutoTokenizer.from_pretrained(_TINY)
    def v5_load_model(locked, lora_dropout):
        base = AutoModelForCausalLM.from_pretrained(_TINY, attn_implementation="eager")
        base.is_loaded_in_4bit = True
        exp = {n: tuple(p.shape) for n, p in base.named_parameters()}
        ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
        return RT.prepare(base, v5_load_tokenizer(locked), lora_dropout, expected=exp, rank=4, alpha=8,
                          endpoint_dtype=torch.float32, endpoint_parameters=ep, compute_dtype=torch.float32,
                          scratch=os.environ["SCRATCH_DIR"])
    v5_make_optimizer = RT.v5_make_optimizer
    v5_optimizer_param_keys = RT.v5_optimizer_param_keys
    v5_train_step = RT.v5_train_step
    v5_eval_loss = RT.v5_eval_loss
    v5_generate = RT.v5_generate
'''


def _cells(cpu=False):
    nb = json.loads(NB.read_text())
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if cpu and "# V7-CELL: hardware" in src:
            src = HW_PRELUDE + src
        elif cpu and "# V7-CELL: runtime" in src:
            src = CPU_RUNTIME
        out.append("\n".join(l for l in src.splitlines() if not l.startswith("%")
                             and "dbutils.library.restartPython" not in l))
    return nb, out


def _run(tmp_path, env, cpu=True, card="a10g", free=None, count=1):
    name, gib, cc, f = CARDS[card]
    _, cells = _cells(cpu)
    script = tmp_path / "v8.py"
    script.write_text("\n\n".join(cells) + "\nprint('REPORT=' + json.dumps(REPORT, default=str))\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    clean = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=1500, cwd=tmp_path,
                       env={**clean, "CUDA_VISIBLE_DEVICES": "", "REPO_ROOT": str(ROOT), "PYTHONPATH": str(ROOT),
                            "SCRATCH_DIR": str(scratch), "FAKE_NAME": name, "FAKE_GIB": str(gib),
                            "FAKE_CC": ".".join(map(str, cc)), "FAKE_FREE_GIB": str(f if free is None else free),
                            "FAKE_COUNT": str(count), **env})
    assert p.returncode == 0, p.stderr[-3000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("REPORT=")][-1]
    return json.loads(line[len("REPORT="):]), p.stdout


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_v8nb"))


def _chat(i, fam):
    a, b = (i * 7) % 29, (i * 3) % 23
    return {"id": f"r{i}", "family": fam, "difficulty": i % 5,
            "messages": [{"role": "user", "content": f"{a}+{b}="}, {"role": "assistant", "content": f"{a + b}"}]}


def _splits(tmp_path, n=150):
    fams = ["net_return", "funding", "risk_sizing"]
    sp = D.make_splits([_chat(i, fams[i % 3]) for i in range(n)], 0.2, 0.2, seed=4)
    paths = {}
    for k, v in sp.items():
        p = tmp_path / f"{k}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in v))
        paths[k] = str(p)
    return paths


def _receipts(tmp_path, card="a10g", kinds=(("stress", "a10g_v7"),), **kw):
    name, gib, cc, _ = CARDS[card]
    fp = HW.fingerprint(HW.fake_facts(name, gib, cc))
    d = tmp_path / "receipts"
    store = RC.ReceiptStore(d)
    for kind, prof in kinds:
        measured = {"peak_reserved_gib": 1.0}
        if kind == "equivalence":
            measured["placement"] = {"endpoints": "gpu_embed_cpu_head", "optimizer": "gpu_fp32_adamw",
                                     "activation_offload": False}
        store.add(RC.make(kind, prof, fp, measured, passed=kw.pop("passed", True), **kw))
    return str(d)


def _env(tiny, d, ck, rec, **extra):
    return {"RUN": "yes", "CONFIRM_GPU": PHRASE, "LICENSE_ACK": "Test Owner 2026-12-10", "TRAIN_JSONL": d["train"],
            "VALIDATION_JSONL": d["validation"], "TEST_JSONL": d["test"], "TINY_PATH": tiny, "CKPT_DEST": str(ck),
            "RECEIPT_DIR": rec, "TRAIN_ROWS": "0", "VAL_ROWS": "0", "LR_GRID": "5e-4,1e-3", "MAX_STEPS": "4",
            "EVAL_EVERY": "2", "PATIENCE": "5", "LORA_DROPOUT": "0.1", "GEN_MAX_NEW_TOKENS": "2",
            "STRESS_STEPS": "1", "ALLOW_SMALL_DATA_FEASIBILITY": "yes", "STAGES": "stress", **extra}


# ================================================================== static
def test_v8_notebook_is_current_derived_from_v7_and_leaves_v7_unchanged():
    assert subprocess.run([sys.executable, str(BUILDER), "--check"]).returncode == 0
    assert subprocess.run([sys.executable, str(ROOT / "scripts/build_quant_v7_notebook.py"), "--check"]).returncode == 0
    v7 = json.loads((ROOT / "notebooks/vincent_quant_32b_a10_v7_memory.ipynb").read_text())
    nb, cells = _cells()
    assert nb["nbformat"] == 4 and len(nb["cells"]) == len(v7["cells"]) + 1
    text = NB.read_text()
    for forbidden in ("LORA_RANK", "lora_alpha=", "load_in_8bit", "TARGET_MODULES", "PASTE", "exec(compile",
                      "I-RUN-THIS-ON-ONE-A10G", "hf_", "dapi"):
        assert forbidden not in text, forbidden
    assert f'GPU_CONFIRM_PHRASE = \\"{PHRASE}\\"' in text                        # separate authorization for training
    pins = json.loads(text.split("PINNED_SOURCES = ")[1].split("\\n")[0].replace('\\"', '"'))
    assert {"vincent/gpu_readiness/profiles.py", "vincent/gpu_readiness/resident.py",
            "vincent/gpu_readiness/receipts.py", "vincent/gpu_readiness/hardware.py",
            "configs/rtx6000/rtx6000_optimized.yaml", "configs/quant_a10g_32b_v7_quality.yaml",
            "vincent/quant/training/v7_memory.py"} <= set(pins)
    for rel, sha in pins.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, rel
    for cell in cells:
        compile(cell, "cell", "exec")


def test_v8_widget_defaults_equal_the_validated_quality_config():
    import yaml
    w = yaml.safe_load((ROOT / "configs/quant_a10g_32b_v7_quality.yaml").read_text())["v7_notebook_widgets"]
    text = NB.read_text()
    for k in ("TRAIN_ROWS", "VAL_ROWS", "EVAL_EVERY"):
        assert f'widget(\\"{k}\\", \\"{w[k]}\\")' in text, k
    assert (w["STAGES"], w["PACKING"], w["LOSS_IMPL"]) == ("all", "block", "chunked")


def test_default_and_forced_dry_run_touch_nothing(tmp_path):
    ck = tmp_path / "ck"
    for env in ({"CKPT_DEST": str(ck)},
                {"CKPT_DEST": str(ck), "RUN": "yes", "CONFIRM_GPU": PHRASE, "LICENSE_ACK": "Test Owner 2026-12-10",
                 "DRY_RUN": "yes", "RECEIPT_DIR": str(tmp_path / "r")}):
        report, out = _run(tmp_path, env, cpu=False)
        assert report["verdict"] == "DRY_RUN" and report["stages"] == {} and not ck.exists()
        assert report["spec_check"]["ok"] and report["pinned_sources"]["ok"] and report["platform"] is None
        for stage in ("hardware", "runtime", "data", "load", "stress_1024", "lr_grid", "selection"):
            assert f"skip {stage}" in out


# ================================================================== authorization guards
@pytest.mark.parametrize("extra,msg", [
    ({"CONFIRM_GPU": "I-RUN-THIS-ON-ONE-A10G"}, "GPU guard"),
    ({"CONFIRM_GPU": "I-AUTHORIZE-GPU-VALIDATION"}, "GPU guard"),                    # validation phrase never trains
    ({"AUTH_EXPIRES_UNIX": str(time.time() - 60)}, "authorization window has expired"),
    ({"EXPECT_NOTEBOOK_SHA256": "0" * 64}, "notebook sha256"),
    ({"RECEIPT_DIR": ""}, "RECEIPT_DIR is required"),
    ({"REQUEST": "both"}, "REQUEST must be"),
    ({"MODE": "turbo"}, "REQUEST must be"),
])
def test_unauthorized_or_malformed_requests_stop_before_any_gpu_work(tmp_path, extra, msg):
    env = _env("-", {"train": "-", "validation": "-", "test": "-"}, tmp_path / "ck", str(tmp_path / "r"), **extra)
    report, out = _run(tmp_path, env)
    assert msg in report["stopped_reason"] and report["verdict"] != "STRESS_PASSED"
    assert "hardware" not in report["stages"] and "skip hardware" in out
    ck = tmp_path / "ck"                     # an authorized-but-refused run leaves only its audit report
    assert not ck.exists() or {p.name for p in ck.iterdir()} == {"reports"}


def test_the_current_notebook_hash_is_accepted(tmp_path, tiny):
    d = _splits(tmp_path)
    env = _env(tiny, d, tmp_path / "ck", _receipts(tmp_path),
               EXPECT_NOTEBOOK_SHA256=hashlib.sha256(NB.read_bytes()).hexdigest(),
               AUTH_EXPIRES_UNIX=str(time.time() + 3600))
    report, _ = _run(tmp_path, env)
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]


# ================================================================== receipts, selection, fallback
def _stopped(tmp_path, tiny, rec, card="a10g", **extra):
    hw = {k: extra.pop(k) for k in ("free", "count") if k in extra}
    d = _splits(tmp_path)
    return _run(tmp_path, _env(tiny, d, tmp_path / "ck", rec, **extra), card=card, **hw)


def test_missing_receipts_refuse_training_before_any_download(tmp_path, tiny):
    report, _ = _stopped(tmp_path, tiny, str(tmp_path / "empty"))
    assert "fresh passing stress receipt" in report["stopped_reason"] and "load" not in report["stages"]
    assert report["selection"]["allowed"] is False and report["verdict"] != "STRESS_PASSED"


@pytest.mark.parametrize("label,kw,needle", [
    ("simulated", {"simulation": True}, "simulation receipt"),
    ("expired", {"now": time.time() - 20 * 86400}, "stale"),
    ("failed", {"passed": False}, "did not pass"),
    ("other code", {"code": "deadbeef"}, "runtime code changed"),
])
def test_simulated_expired_failed_or_foreign_code_receipts_are_rejected(tmp_path, tiny, label, kw, needle):
    report, _ = _stopped(tmp_path, tiny, _receipts(tmp_path, **kw))
    assert needle in report["stopped_reason"], report["stopped_reason"]
    assert "load" not in report["stages"]


def test_a_receipt_from_other_hardware_is_rejected(tmp_path, tiny):
    report, _ = _stopped(tmp_path, tiny, _receipts(tmp_path, card="rtx", kinds=(("stress", "a10g_v7"),)))
    assert "hardware fingerprint differs" in report["stopped_reason"]


def test_a10g_trains_with_a_valid_receipt_and_keeps_the_validated_profile(tmp_path, tiny):
    report, _ = _stopped(tmp_path, tiny, _receipts(tmp_path))
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]
    assert (report["platform"], report["profile"]) == ("a10g", "a10g_v7")
    assert report["selection"]["stress_receipt"] and report["selection"]["fallback"] is False
    st = report["stages"]["stress_1024"]
    assert st["activation_offload"] and st["sequence_tokens"] == 1024
    assert report["stages"]["activation_offload_equivalence"]["passed"] if "activation_offload_equivalence" in report["stages"] else True


def test_rtx_request_on_a10g_needs_explicit_fallback_authorization(tmp_path, tiny):
    rec = _receipts(tmp_path)
    report, _ = _stopped(tmp_path, tiny, rec, REQUEST="rtx6000")
    assert "A10G fallback not authorized" in report["stopped_reason"] and "load" not in report["stages"]
    shutil.rmtree(tmp_path / "ck", ignore_errors=True)
    report, _ = _stopped(tmp_path, tiny, rec, REQUEST="rtx6000", ALLOW_A10G_FALLBACK="yes")
    assert report["verdict"] == "STRESS_PASSED" and report["selection"]["fallback"] is True
    assert (report["platform"], report["profile"]) == ("a10g", "a10g_v7")        # same model, same rank


def test_rtx_conservative_uses_the_a10g_placement(tmp_path, tiny):
    rec = _receipts(tmp_path, card="rtx", kinds=(("stress", "rtx6000_conservative"),))
    report, _ = _stopped(tmp_path, tiny, rec, card="rtx", free=90)
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]
    assert (report["platform"], report["profile"]) == ("rtx_pro_6000_blackwell", "rtx6000_conservative")
    assert report["stages"]["stress_1024"]["activation_offload"] is True
    assert report["placement_equivalence_passed"] is False                          # offload placement: no resident move


def test_rtx_optimized_needs_every_receipt_otherwise_falls_back_to_conservative(tmp_path, tiny):
    only_cons = _receipts(tmp_path, card="rtx", kinds=(("stress", "rtx6000_conservative"),))
    report, _ = _stopped(tmp_path, tiny, only_cons, card="rtx", free=90, MODE="optimized")
    assert report["profile"] == "rtx6000_conservative"
    assert "optimized placement not yet validated" in " ".join(report["selection"]["reasons"])
    shutil.rmtree(tmp_path / "ck", ignore_errors=True)
    prereq = _receipts(tmp_path, card="rtx", kinds=(("stress", "rtx6000_conservative"),
                                                    ("equivalence", "rtx6000_optimized")))
    report, _ = _stopped(tmp_path, tiny, prereq, card="rtx", free=90, MODE="optimized")
    assert report["selection"]["allowed"] is False and report["verdict"] != "STRESS_PASSED"
    assert "load" not in report["stages"]
    assert "fresh passing stress receipt for rtx6000_optimized" in report["stopped_reason"]


def test_rtx_optimized_runs_the_resident_runtime_after_placement_equivalence(tmp_path, tiny):
    rec = _receipts(tmp_path, card="rtx", kinds=(("stress", "rtx6000_conservative"),
                                                 ("equivalence", "rtx6000_optimized"),
                                                 ("stress", "rtx6000_optimized")))
    report, _ = _stopped(tmp_path, tiny, rec, card="rtx", free=90, MODE="optimized")
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]
    assert report["profile"] == "rtx6000_optimized" and report["placement_equivalence_passed"] is True
    assert report["stages"]["stress_1024"]["activation_offload"] is False
    assert report["stages"]["resident_endpoints"]["dtype"] == "float32" if "resident_endpoints" in report["stages"] else True


@pytest.mark.parametrize("kw,card,needle", [
    ({"count": 2}, "a10g", "2 GPUs visible"),
    ({"free": 5}, "a10g", "insufficient free GPU memory"),
])
def test_multi_gpu_or_insufficient_memory_stops_before_any_download(tmp_path, tiny, kw, card, needle):
    report, _ = _stopped(tmp_path, tiny, _receipts(tmp_path), card=card, **kw)
    assert needle in report["stopped_reason"] and "load" not in report["stages"]


def test_unsupported_card_is_refused(tmp_path, tiny):
    d = _splits(tmp_path)
    env = _env(tiny, d, tmp_path / "ck", str(tmp_path / "r"), FAKE_NAME="NVIDIA RTX 6000 Ada Generation",
               FAKE_GIB="47.5", FAKE_CC="8.9")
    report, _ = _run(tmp_path, env)
    assert "no validated profile" in report["stopped_reason"] and "load" not in report["stages"]


# ================================================================== the unchanged V7 training path on the V8 runtimes
def test_full_training_on_the_resident_profile_selects_on_validation_and_resumes(tmp_path, tiny):
    d = _splits(tmp_path)
    ck = tmp_path / "ck"
    rec = _receipts(tmp_path, card="rtx", kinds=(("stress", "rtx6000_conservative"), ("equivalence", "rtx6000_optimized"),
                                                 ("stress", "rtx6000_optimized")))
    env = _env(tiny, d, ck, rec, card="rtx", MODE="optimized", STAGES="all", FAKE_NAME=CARDS["rtx"][0],
               FAKE_GIB=str(CARDS["rtx"][1]), FAKE_CC="12.0", FAKE_FREE_GIB="90")
    report, _ = _run(tmp_path, env, card="rtx")
    assert report["verdict"] == "GATE_EVALUATED", report["stopped_reason"]
    assert report["profile"] == "rtx6000_optimized" and report["placement_equivalence_passed"] is True
    assert set(report["stages"]["lr_grid"]) == {"0.0005", "0.001"}
    sel = json.loads((ck / "selection_log.json").read_text())
    assert sel["split_used_for_selection"] == "validation" and sel["test_accessed"] is False
    # baseline (adapter disabled) vs fine-tuned on the frozen test set, compared per family for all eight families
    gate = json.loads((ck / "quality_gate" / "gate_report.json").read_text())
    per = gate["checks"]["no_family_regression"]["families"]
    assert set(per) == {"funding", "margin", "micro", "pnl", "research", "risk", "scanner", "sizing"}, gate.get("status")
    assert all(d["n"] == 60 and {"base_correct", "delta", "ci95"} <= set(d) for d in per.values()), per
    for arm in ("base_replies", "candidate_replies", "base_losses", "candidate_losses"):
        assert sum(1 for _ in open(ck / "quality_gate" / f"{arm}.jsonl")) == 480, arm
    report2, _ = _run(tmp_path, env, card="rtx")                                    # resume: nothing retrained
    assert report2["verdict"] == "GATE_EVALUATED" and "skipped" in report2["stages"]["stress_1024"]
    assert report2["stages"]["selection"]["checkpoint"] == report["stages"]["selection"]["checkpoint"]
