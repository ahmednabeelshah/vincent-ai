"""Build notebooks/vincent_gpu_smoke_rtxpro6000.ipynb: a self-contained Databricks GPU smoke test (no repo import).

Design: every stage cell runs only while STATE["stop"] is None; any failed check or stopping condition sets it and all
later stages skip. The final cell ALWAYS runs and consolidates results. Nothing downloads or uses the GPU unless the
operator sets RUN=yes and LICENSE_ACK (A0) in the widgets.

    python scripts/build_smoke_notebook.py            # writes the .ipynb
    python scripts/build_smoke_notebook.py --check    # fails if the committed .ipynb is stale
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "vincent_gpu_smoke_rtxpro6000.ipynb"

SMOKE_MODEL, SMOKE_REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
BIG_MODEL, BIG_REV = "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"

MD_INTRO = f"""# Vincent GPU smoke test: Qwen3 QLoRA on NVIDIA RTX PRO 6000 Blackwell (A1)

Measures what CPU-side estimates cannot: hardware detection, sm_120 support in the installed stack, NF4 4-bit correctness,
bf16 throughput, a short QLoRA run on **{SMOKE_MODEL}** (pinned `{SMOKE_REV[:12]}`), peak VRAM, and optionally a 4-bit
QLoRA step on **{BIG_MODEL}** (pinned `{BIG_REV[:12]}`, ~65 GB download).

**Safety:** nothing touches the GPU or downloads weights unless the widgets set `RUN=yes` and `LICENSE_ACK` (A0, see
`docs/runbooks/A0_A1_manual_execution.md`). Any failed check or stopping condition skips every later stage; the
**last cell always runs** and prints one consolidated JSON report. Expected GPU time: ~10-15 min (smoke), ~25-35 min with
`LOAD_32B=yes`. Hard cap: `MAX_MINUTES` (default 20; 45 is enough for the 32B test).

**Cluster:** single node, 1x RTX PRO 6000 Blackwell, ML runtime with Python >= 3.10, auto-termination <= 30 min.
"""

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    CELLS.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md(MD_INTRO)
code("""
# Install the training stack. bitsandbytes >= 0.50.2 ships sm_120 kernels (verified 2026-12-08 from the wheel).
# vLLM is deliberately NOT installed here (it pins an older torch).
%pip install -q "bitsandbytes>=0.50.2" "transformers>=5.0" "peft>=0.22" "accelerate" "safetensors"
""")
code("""
dbutils.library.restartPython()  # noqa: F821 - Databricks builtin; skip this cell outside Databricks
""")
md("## 1. Parameters and stopping conditions")
code(f"""
import json, os, time, traceback, subprocess, platform
T0 = time.time()

def widget(name, default):
    try:
        dbutils.widgets.text(name, default)          # noqa: F821
        return dbutils.widgets.get(name).strip()     # noqa: F821
    except NameError:
        return os.environ.get(name, default).strip()

RUN = widget("RUN", "no").lower() in ("yes", "true", "1")                    # must be set explicitly
LICENSE_ACK = widget("LICENSE_ACK", "")                                      # A0: "<name> <YYYY-MM-DD>"
LOAD_32B = widget("LOAD_32B", "no").lower() in ("yes", "true", "1")
ALLOW_OTHER_GPU = widget("ALLOW_OTHER_GPU", "no").lower() in ("yes", "true", "1")
MAX_MINUTES = float(widget("MAX_MINUTES", "20"))                             # hard wall-clock cap for the whole notebook
STEP_TIMEOUT_S = float(widget("STEP_TIMEOUT_S", "60"))                       # any single training step slower than this stops
VRAM_STOP_FRACTION = float(widget("VRAM_STOP_FRACTION", "0.95"))             # stop if peak reserved VRAM exceeds this share
SMOKE = {{"model": "{SMOKE_MODEL}", "revision": "{SMOKE_REV}", "steps": 30, "seq": 1024, "rank": 64}}
BIG = {{"model": "{BIG_MODEL}", "revision": "{BIG_REV}", "steps": 3, "seq": 2048, "rank": 64,
       "estimate_gib": {{"chunked_loss": 30.1, "unchunked_loss": 32.3, "repo_estimator": 34.4}}}}
STATE = {{"stop": None, "stages": {{}}, "params": dict(RUN=RUN, LOAD_32B=LOAD_32B, MAX_MINUTES=MAX_MINUTES,
         STEP_TIMEOUT_S=STEP_TIMEOUT_S, VRAM_STOP_FRACTION=VRAM_STOP_FRACTION, ALLOW_OTHER_GPU=ALLOW_OTHER_GPU,
         license_ack=LICENSE_ACK, smoke=SMOKE, big=BIG)}}

def stop(reason):
    if STATE["stop"] is None:
        STATE["stop"] = reason
    print("STOP:", reason)

def minutes_left():
    return MAX_MINUTES - (time.time() - T0) / 60

def go(stage, need_minutes=0.0):
    if STATE["stop"]:
        print(f"skip {{stage}}: stopped ({{STATE['stop']}})"); return False
    if minutes_left() < need_minutes:
        stop(f"time budget: {{minutes_left():.1f}} min left < {{need_minutes}} needed for {{stage}}"); return False
    return True

if not RUN:
    stop("RUN is not 'yes' (dry run: nothing executed on the GPU)")
elif len(LICENSE_ACK) < 8:
    stop("LICENSE_ACK empty: complete A0 (read the Apache-2.0 licences) and enter '<your name> <YYYY-MM-DD>'")
print(json.dumps(STATE["params"], indent=1))
""")
md("## 2. Hardware detection")
code("""
if go("hardware"):
    try:
        import torch
        hw = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "cuda_available": torch.cuda.is_available()}
        try:
            hw["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:
            hw["nvidia_smi"] = f"unavailable: {type(e).__name__}"
        if not hw["cuda_available"]:
            stop("no CUDA device visible to torch")
        else:
            p = torch.cuda.get_device_properties(0)
            hw.update(device=p.name, gpu_count=torch.cuda.device_count(), capability=list(torch.cuda.get_device_capability(0)),
                      vram_gib=round(p.total_memory / 2**30, 2), sm_count=p.multi_processor_count)
            hw["is_rtx_pro_6000_blackwell"] = ("RTX PRO 6000" in p.name and hw["capability"] == [12, 0])
            if not hw["is_rtx_pro_6000_blackwell"] and not ALLOW_OTHER_GPU:
                stop(f"unexpected GPU {p.name} sm_{hw['capability'][0]}{hw['capability'][1]} (set ALLOW_OTHER_GPU=yes to continue)")
            if hw["vram_gib"] < 80 and LOAD_32B:
                stop(f"LOAD_32B needs ~40+ GiB headroom; device has {hw['vram_gib']} GiB")
        STATE["stages"]["hardware"] = hw
        print(json.dumps(hw, indent=1))
    except Exception as e:
        stop(f"hardware detection failed: {type(e).__name__}: {e}")
""")
md("## 3. Dependency compatibility (sm_120)")
code("""
if go("dependencies"):
    try:
        import importlib, glob
        import torch
        dep = {}
        for m in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors"):
            try:
                dep[m] = importlib.import_module(m).__version__
            except Exception as e:
                dep[m] = f"MISSING ({type(e).__name__})"
        archs = torch.cuda.get_arch_list()
        dep["torch_arch_list"] = archs
        dep["torch_has_sm120"] = any(a in ("sm_120", "sm_120a", "compute_120") for a in archs)
        import bitsandbytes as bnb
        libs = glob.glob(os.path.join(os.path.dirname(bnb.__file__), "libbitsandbytes_cuda*.so"))
        dep["bnb_libs_with_sm120"] = sorted(os.path.basename(l) for l in libs if b"sm_120" in open(l, "rb").read())
        from packaging.version import Version
        dep["bnb_version_ok"] = Version(bnb.__version__) >= Version("0.50.2")
        STATE["stages"]["dependencies"] = dep
        print(json.dumps(dep, indent=1))
        missing = [m for m, v in dep.items() if isinstance(v, str) and v.startswith("MISSING")]
        if missing:
            stop(f"missing packages: {missing}")
        elif not dep["torch_has_sm120"]:
            stop(f"installed torch {torch.__version__} has no sm_120 kernels (arch list {archs}); install a CUDA>=12.8 build")
        elif not dep["bnb_libs_with_sm120"] or not dep["bnb_version_ok"]:
            stop("bitsandbytes lacks sm_120 kernels; install bitsandbytes>=0.50.2")
    except Exception as e:
        stop(f"dependency check failed: {type(e).__name__}: {e}")
""")
md("## 4. Kernel checks and throughput (bf16 matmul, SDPA, NF4)")
code("""
if go("kernels", need_minutes=2):
    try:
        import torch
        k = {}
        def tflops(n=8192, iters=20):
            a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
            for _ in range(3): a @ b
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(iters): a @ b
            torch.cuda.synchronize()
            return round(2 * n ** 3 * iters / (time.perf_counter() - t) / 1e12, 1)
        k["bf16_matmul_tflops"] = tflops()
        from torch.nn.attention import SDPBackend, sdpa_kernel
        q = torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k["sdpa"] = {}
        for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
            try:
                with sdpa_kernel(be):
                    torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
                torch.cuda.synchronize(); k["sdpa"][name] = "ok"
            except Exception as e:
                k["sdpa"][name] = f"{type(e).__name__}: {str(e)[:120]}"
        import bitsandbytes as bnb
        torch.manual_seed(0)
        lin = bnb.nn.Linear4bit(4096, 4096, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
        x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = bnb.functional.dequantize_4bit(lin.weight.data, lin.weight.quant_state).float()
        ref = x.detach().float() @ w.t()
        y = lin(x); y.float().sum().backward()
        rel = float((y.float() - ref).abs().max() / ref.abs().max())
        k["nf4"] = {"forward_max_rel_err": round(rel, 5), "backward_grad_finite": bool(torch.isfinite(x.grad).all())}
        STATE["stages"]["kernels"] = k
        print(json.dumps(k, indent=1))
        if k["sdpa"]["efficient"] != "ok" and k["sdpa"]["flash"] != "ok":
            stop("no working SDPA backend on this device")
        elif rel > 0.02 or not k["nf4"]["backward_grad_finite"]:
            stop(f"NF4 kernel mismatch (rel err {rel:.4f})")
        del q, x, y, lin, w, ref; torch.cuda.empty_cache()
    except Exception as e:
        stop(f"kernel checks failed: {type(e).__name__}: {e}")
""")
md("## 5. QLoRA validation (with step timeout, NaN and VRAM stopping conditions)")
code("""
def qlora_run(spec, label):
    import gc, math, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory
    r = {"model": spec["model"], "revision": spec["revision"], "seq": spec["seq"], "rank": spec["rank"]}
    t = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(spec["model"], revision=spec["revision"], quantization_config=q4,
                                                 attn_implementation="sdpa", dtype=torch.bfloat16, device_map={"": 0})
    r["load_seconds"] = round(time.perf_counter() - t, 1)
    r["vram_after_load_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=spec["rank"], lora_alpha=2 * spec["rank"], lora_dropout=0.0,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    r["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    text = " ".join(f"Q: {a} + {b} = ? A: {a + b}." for a in range(100, 400) for b in (7, 13))
    batch = tok([text], return_tensors="pt", truncation=True, max_length=spec["seq"]).to(0)
    ntok = batch["input_ids"].numel()
    losses, times = [], []
    model.train()
    for step in range(spec["steps"]):
        if minutes_left() < 1:
            stop(f"{label}: time budget reached at step {step}"); break
        s = time.perf_counter()
        out = model(**batch, labels=batch["input_ids"])
        out.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - s
        loss = float(out.loss)
        losses.append(round(loss, 4)); times.append(dt)
        if not math.isfinite(loss):
            stop(f"{label}: non-finite loss at step {step}"); break
        if dt > STEP_TIMEOUT_S:
            stop(f"{label}: step {step} took {dt:.0f}s > STEP_TIMEOUT_S"); break
        if torch.cuda.max_memory_reserved() > VRAM_STOP_FRACTION * total:
            stop(f"{label}: reserved VRAM above {VRAM_STOP_FRACTION:.0%} of device"); break
    steady = times[1:] or times
    r.update(steps_done=len(losses), loss_first=losses[0] if losses else None, loss_last=losses[-1] if losses else None,
             loss_decreased=bool(losses) and losses[-1] < losses[0],
             tokens_per_step=ntok, step_seconds_median=round(sorted(steady)[len(steady) // 2], 3) if steady else None,
             train_tokens_per_s=round(ntok * len(steady) / sum(steady), 1) if steady else None,
             peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
             peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    del model, opt, out, batch; gc.collect(); torch.cuda.empty_cache()
    return r

if go("qlora_0.6b", need_minutes=4):
    try:
        res = qlora_run(SMOKE, "qlora_0.6b")
        STATE["stages"]["qlora_0.6b"] = res
        print(json.dumps(res, indent=1))
        if res["steps_done"] == SMOKE["steps"] and not res["loss_decreased"]:
            stop("qlora_0.6b: loss did not decrease over the smoke run")
    except Exception as e:
        stop(f"qlora_0.6b failed: {type(e).__name__}: {str(e)[:300]}")
""")
md("## 6. Optional: Qwen3-32B 4-bit QLoRA steps (`LOAD_32B=yes`, ~65 GB download)")
code("""
if LOAD_32B and go("qlora_32b", need_minutes=15):
    try:
        res = qlora_run(BIG, "qlora_32b")
        res["estimate_gib"] = BIG["estimate_gib"]
        res["peak_vs_unchunked_estimate"] = round(res["peak_allocated_gib"] / BIG["estimate_gib"]["unchunked_loss"], 2)
        STATE["stages"]["qlora_32b"] = res
        print(json.dumps(res, indent=1))
    except Exception as e:
        stop(f"qlora_32b failed: {type(e).__name__}: {str(e)[:300]}")
elif not LOAD_32B:
    print("LOAD_32B=no: 32B test skipped by configuration")
""")
md("## 7. Consolidated results (always runs)")
code("""
import json, time
stages = STATE["stages"]
hw, dep, k = stages.get("hardware", {}), stages.get("dependencies", {}), stages.get("kernels", {})
small, big = stages.get("qlora_0.6b", {}), stages.get("qlora_32b", {})
checks = {
    "rtx_pro_6000_blackwell_detected": hw.get("is_rtx_pro_6000_blackwell"),
    "torch_sm120": dep.get("torch_has_sm120"),
    "bitsandbytes_sm120": bool(dep.get("bnb_libs_with_sm120")) if dep else None,
    "sdpa_ok": (k.get("sdpa", {}).get("flash") == "ok" or k.get("sdpa", {}).get("efficient") == "ok") if k else None,
    "nf4_ok": (k.get("nf4", {}).get("forward_max_rel_err", 1) <= 0.02) if k else None,
    "qlora_small_trains": small.get("loss_decreased"),
    "qlora_32b_fits": (big.get("steps_done", 0) == BIG["steps"]) if big else None,
}
required = [v for key, v in checks.items() if key != "qlora_32b_fits" or LOAD_32B]
REPORT = {
    "verdict": ("PASS" if STATE["stop"] is None and all(v is True for v in required)
                else "DRY_RUN" if not RUN else "FAIL"),
    "stopped_reason": STATE["stop"],
    "checks": checks,
    "measured": {"bf16_matmul_tflops": k.get("bf16_matmul_tflops"),
                 "qlora_0.6b_tokens_per_s": small.get("train_tokens_per_s"),
                 "qlora_0.6b_peak_vram_gib": small.get("peak_allocated_gib"),
                 "qlora_32b_tokens_per_s": big.get("train_tokens_per_s"),
                 "qlora_32b_peak_vram_gib": big.get("peak_allocated_gib"),
                 "qlora_32b_estimate_gib": BIG["estimate_gib"]},
    "elapsed_minutes": round((time.time() - T0) / 60, 2),
    "stages": stages, "params": STATE["params"],
    "next": "Paste this JSON into runs/gpu_smoke/gpu_smoke.json in the repo, then: python scripts/gpu_budget.py "
            "--tflops <bf16_matmul_tflops> --usd-per-gpu-hour <rate> --out docs/results/gpu_budget.json",
}
try:
    import torch; torch.cuda.empty_cache()
except Exception:
    pass
print(json.dumps(REPORT, indent=1, default=str))
print("\\nTerminate the cluster now if you are done (auto-termination is the backstop).")
""")

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "application/vnd.databricks.v1+notebook": {"notebookName": "vincent_gpu_smoke_rtxpro6000", "language": "python",
                                                    "widgets": {}, "dashboards": [], "notebookMetadata": {}},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def render() -> str:
    for i, c in enumerate(NOTEBOOK["cells"]):
        c["id"] = f"cell-{i:02d}"
    return json.dumps(NOTEBOOK, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = render()
    if a.check:
        sys.exit(0 if OUT.exists() and OUT.read_text(encoding="utf-8") == text else 1)
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
