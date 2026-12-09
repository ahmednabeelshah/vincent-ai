"""V7 notebook (owner-run): dry run, then the committed notebook executed end to end on CPU.

The CPU runs replace exactly two cells, as the V6 tests do: the A10G hardware check and the GPU NF4 load (a tiny Qwen3
goes through the REAL V7MemoryRuntime.prepare: disk FP32 endpoints, CPU routes, activation offload, probes). Everything
else is the committed notebook: allocator configuration, write probe, length repair, live offload equivalence, the
1024-token stress test with the layer profile, failure capture, LR grid, validation selection and the frozen-test gate.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")
from helpers import make_tiny_hf  # noqa: E402

from vincent.quant.training import data as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks/vincent_quant_32b_a10_v7_memory.ipynb"
BUILDER = ROOT / "scripts/build_quant_v7_notebook.py"
GPU_PHRASE = "I-RUN-THIS-ON-ONE-A10G"

CPU_HARDWARE_CELL = '''
STATE["stages"]["hardware"] = {"test": "cpu stand-in for the A10G check"}
'''
CPU_RUNTIME_CELL = '''
# TEST-ONLY: V7MemoryRuntime on CPU; only the GPU NF4 32B load is replaced by a tiny Qwen3 load.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
_TINY = os.environ["TINY_PATH"]
_ARCH = {"layers": 2, "hidden": 32, "intermediate": 64, "heads": 2, "kv_heads": 1, "head_dim": 16, "vocab": 0}
_orig_validate = SPEC.validate_peft_model
SPEC.validate_peft_model = lambda m: _orig_validate(m, arch=_ARCH, rank=4, alpha=8)
if go("runtime"):
    RT = V7.V7MemoryRuntime(SPEC.LOCKED, device="cpu", minutes_left=minutes_left, step_timeout_s=STEP_TIMEOUT_S,
                            seed=SEED, record=STATE["stages"], max_seq=SEQ_LEN, max_gen_seq=16384,
                            activation_offload=ACT_OFFLOAD, profile_layers=PROFILE_LAYERS,
                            memory_history_entries=MEMORY_HISTORY, allocator=STATE.get("allocator"),
                            dump_dir=str(AS.resolve_destination(CKPT_DEST) / "memory"))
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
    if os.environ.get("INJECT_STEP_OOM"):           # TEST-ONLY: an allocator OOM inside the first training step
        _V5_STEP = V7.V5OffloadRuntime.v5_train_step
        def _oom_step(self, *a, **k):
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 250.00 MiB. GPU 0 has a total "
                "capacity of 22.06 GiB of which 120.19 MiB is free. Of the allocated memory 18.80 GiB is allocated "
                "by PyTorch, and 1.04 GiB is reserved by PyTorch but unallocated.")
        V7.V5OffloadRuntime.v5_train_step = _oom_step
'''


def _nb_code(replace=None):
    nb = json.loads(NB.read_text())
    out = []
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            for marker, new in (replace or {}).items():
                if f"# V7-CELL: {marker}" in src:
                    src = new
            out.append("\n".join(l for l in src.splitlines()
                                 if not l.startswith("%") and "dbutils.library.restartPython" not in l))
    return nb, out


def _run_nb(tmp_path, env, cpu=False):
    _, cells = _nb_code({"hardware": CPU_HARDWARE_CELL, "runtime": CPU_RUNTIME_CELL} if cpu else None)
    script = tmp_path / "v7.py"
    script.write_text("\n\n".join(cells) + "\nprint('REPORT=' + json.dumps(REPORT, default=str))\n"
                      "print('ALLOC_ENV=' + os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    clean = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=1200, cwd=tmp_path,
                       env={**clean, "CUDA_VISIBLE_DEVICES": "", "REPO_ROOT": str(ROOT), "PYTHONPATH": str(ROOT),
                            "SCRATCH_DIR": str(scratch), **env})
    assert p.returncode == 0, p.stderr[-3000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("REPORT=")][-1]
    return json.loads(line[len("REPORT="):]), p.stdout


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_hf(tmp_path_factory.mktemp("tiny_v7nb"))


def _chat(i, fam, long=False):
    a, b = (i * 7) % 29, (i * 3) % 23
    user = f"{a}+{b}=" + (" pad" * 700 if long else "")
    return {"id": f"r{i}", "family": fam, "difficulty": i % 5,
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": f"{a + b}"}]}


def _write_splits(tmp_path, n=150, long_every=0, long_family=None):
    fams = ["net_return", "funding", "risk_sizing"]
    rows = []
    for i in range(n):
        fam = fams[i % 3]
        long = bool(long_every) and i % long_every == 0 and (long_family is None or fam == long_family)
        rows.append(_chat(i, fam, long))
    sp = D.make_splits(rows, 0.2, 0.2, seed=4)
    paths = {}
    for k, v in sp.items():
        p = tmp_path / f"{k}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in v))
        paths[k] = str(p)
    return paths


def _base(tiny, d, ck, **extra):
    return {"RUN": "yes", "CONFIRM_GPU": GPU_PHRASE, "LICENSE_ACK": "Test Owner 2026-12-09", "TRAIN_JSONL": d["train"],
            "VALIDATION_JSONL": d["validation"], "TEST_JSONL": d["test"], "TINY_PATH": tiny, "CKPT_DEST": str(ck),
            "TRAIN_ROWS": "0", "VAL_ROWS": "0", "LR_GRID": "5e-4,1e-3", "MAX_STEPS": "4", "EVAL_EVERY": "2",
            "PATIENCE": "5", "LORA_DROPOUT": "0.1", "GEN_MAX_NEW_TOKENS": "2", "STRESS_STEPS": "1",
            "ALLOW_SMALL_DATA_FEASIBILITY": "yes", **extra}


# ================================================================== static
def test_v7_notebook_valid_current_pinned_and_guarded():
    nb, cells = _nb_code()
    assert nb["nbformat"] == 4 and "application/vnd.databricks.v1+notebook" in nb["metadata"]
    for src in cells:
        compile(src, "cell", "exec")
    assert subprocess.run([sys.executable, str(BUILDER), "--check"]).returncode == 0
    text = NB.read_text()
    for needed in ("v7_memory as V7", "V7.V7MemoryRuntime(", "V7.configure_allocator(ALLOC_CONF)",
                   "activation_offload_equivalence", "VD.write_probe", "VD.length_repair", "RT.stress(",
                   "SEQ_LEN = 1024", "dbutils.notebook.exit", "V5.verbatim_check()", "selection_log.json",
                   "test_evaluation_lock.json", "capture(\\\"stress_1024\\\", e)", GPU_PHRASE):
        assert needed in text, needed
    for forbidden in ("LORA_RANK", "lora_alpha=", "load_in_8bit", "TARGET_MODULES", "PASTE", "exec(compile",
                      "DATABRICKS_TOKEN", "dapi"):
        assert forbidden not in text, forbidden
    pins = json.loads(text.split("PINNED_SOURCES = ")[1].split("\\n")[0].replace('\\"', '"'))
    assert {"vincent/quant/training/v7_memory.py", "vincent/quant/training/v7_data.py",
            "vincent/quant/training/v5_offload.py"} <= set(pins)


def test_v7_notebook_default_dry_run_touches_nothing(tmp_path):
    ck = tmp_path / "ck"
    report, out = _run_nb(tmp_path, {"CKPT_DEST": str(ck)})
    assert report["verdict"] == "DRY_RUN" and report["stages"] == {} and not ck.exists()   # no write probe either
    assert report["spec_check"]["ok"] and report["v5_verbatim"]["ok"] and report["pinned_sources"]["ok"]
    assert report["allocator"]["env_after"] == "expandable_segments:True"
    assert report["allocator"]["cuda_initialised_before"] is False
    assert "ALLOC_ENV=expandable_segments:True" in out
    d = report["v6_failure_diagnosis"]
    assert d["endpoint_blocks_not_returned"] and d["adapter_reserved_headroom_to_limit_gib"] == pytest.approx(0.7, abs=1e-3)
    assert report["promotion_allowed"] is False and not report["quality_claim_allowed"]
    for stage in ("runtime", "data", "load", "offload_equivalence", "stress_1024", "lr_grid", "selection"):
        assert f"skip {stage}" in out


def test_v7_notebook_rejects_unsafe_allocator_settings(tmp_path):
    report, _ = _run_nb(tmp_path, {"RUN": "yes", "CONFIRM_GPU": GPU_PHRASE, "LICENSE_ACK": "Test Owner 2026-12-09",
                                   "ALLOC_CONF": "expandable_segments:False"})
    assert "ALLOC_CONF must contain" in report["stopped_reason"]
    report, _ = _run_nb(tmp_path, {"RUN": "yes", "CONFIRM_GPU": GPU_PHRASE, "LICENSE_ACK": "Test Owner 2026-12-09",
                                   "ALLOC_CONF": "expandable_segments:True,pinned_use_cuda_host_register:True"})
    assert "ALLOC_CONF must contain" in report["stopped_reason"]


# ================================================================== CPU end to end
def test_v7_stress_with_length_repair_probe_equivalence_and_profile(tiny, tmp_path):
    d = _write_splits(tmp_path, long_every=10)                        # ~10 % over 1024 tokens, all families
    ck = tmp_path / "ck"
    report, _ = _run_nb(tmp_path, _base(tiny, d, ck, STAGES="stress"), cpu=True)
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]
    assert report["resume_plan"]["write_probe_passed"] is True
    data = report["stages"]["data"]
    rep = data["length_repair"]["train"]
    assert rep["dropped"] > 0 and rep["truncated"] == 0 and rep["full_training"] is False
    assert data["dropped_over_length_after_subset"] == {"train": 0, "validation": 0}
    assert report["stress_only_repair"] is True
    eq = report["stages"]["activation_offload_equivalence"]
    assert eq["passed"] and eq["bitwise_equal"]
    st = report["stages"]["stress_1024"]
    assert st["sequence_tokens"] == 1024 and st["passed"] and st["adapter_reset_verified"] and st["activation_offload"]
    assert st["layer_profile"]["event_kinds"]["backward_end"] == 2                  # 1 step x 2 layers
    phases = [p["phase"] for p in report["stages"]["memory_v7"]["phases"]]
    assert {"ready", "stress_start", "stress_step_0", "stress_end"} <= set(phases)
    assert report["memory_failures"] == []
    assert list((ck / "reports").glob("report_*.json"))


def test_v7_failure_inside_stress_is_captured_with_numbers_and_files(tiny, tmp_path):
    d = _write_splits(tmp_path)
    ck = tmp_path / "ck"
    report, _ = _run_nb(tmp_path, _base(tiny, d, ck, STAGES="stress", INJECT_STEP_OOM="1"), cpu=True)
    assert report["verdict"] == "FAIL" and "stress test failed: OutOfMemoryError" in report["stopped_reason"]
    fails = report["memory_failures"]
    assert len(fails) == 1 and fails[0]["stage"] == "train_step" and fails[0]["is_out_of_memory"]
    assert fails[0]["oom"]["tried_to_allocate_bytes"] == 250 * 2 ** 20
    assert fails[0]["oom"]["reserved_unallocated_bytes"] == int(1.04 * 2 ** 30)
    assert Path(fails[0]["file"]).is_file() and Path(fails[0]["file"]).parent == ck / "memory"
    assert report["stages"]["stress_1024"]["passed"] is False
    assert json.loads((ck / "grid_state.json").read_text())["stress"]["passed"] is False


def test_v7_full_training_refuses_a_distribution_changing_length_repair(tiny, tmp_path):
    d = _write_splits(tmp_path, long_every=2, long_family="funding")    # half of one family over length
    ck = tmp_path / "ck"
    report, _ = _run_nb(tmp_path, _base(tiny, d, ck), cpu=True)
    assert report["verdict"] == "FAIL" and "length repair refused for full training" in report["stopped_reason"]
    assert "family 'funding'" in report["stopped_reason"] and "lr_grid" not in report["stages"]
    report, _ = _run_nb(tmp_path, _base(tiny, d, tmp_path / "ck2", STAGES="stress"), cpu=True)   # stress: recorded
    assert report["verdict"] == "STRESS_PASSED", report["stopped_reason"]
    assert report["stages"]["data"]["length_repair"]["train"]["problems"]


def test_v7_full_run_grid_selection_gate_and_resume(tiny, tmp_path):
    d = _write_splits(tmp_path, long_every=15)                       # small repair, accepted for full training
    ck = tmp_path / "ck"
    report, _ = _run_nb(tmp_path, _base(tiny, d, ck), cpu=True)
    assert report["verdict"] == "GATE_EVALUATED", report["stopped_reason"]
    assert report["stages"]["data"]["length_repair"]["train"]["accepted"] is True
    assert report["stages"]["data"]["length_repair"]["train"]["full_training"] is True
    assert set(report["stages"]["lr_grid"]) == {"0.0005", "0.001"}
    sel = json.loads((ck / "selection_log.json").read_text())
    assert sel["split_used_for_selection"] == "validation" and sel["test_accessed"] is False
    assert report["quality_claim_allowed"] is False                    # feasibility-only data never claims quality
    report2, _ = _run_nb(tmp_path, _base(tiny, d, ck), cpu=True)       # resume: nothing retrained
    assert report2["verdict"] == "GATE_EVALUATED" and "skipped" in report2["stages"]["stress_1024"]
    assert report2["stages"]["selection"]["checkpoint"] == report["stages"]["selection"]["checkpoint"]
