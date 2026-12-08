# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 11 - GPU smoke test: RTX PRO 6000 Blackwell readiness for Qwen3-32B QLoRA
# MAGIC Answers, with measurements, the questions the CPU-side estimates cannot: does this node's stack run sm_120 kernels for
# MAGIC bf16, SDPA and bitsandbytes NF4; does a small QLoRA train end to end; does Qwen3-32B load in 4-bit and how much VRAM it takes.
# MAGIC
# MAGIC **Safety defaults:** `DRY_RUN=true` prints the plan and exits (no download, no GPU time). Only an explicit `DRY_RUN=false`
# MAGIC runs. `LOAD_32B=true` additionally downloads ~65 GB of Qwen3-32B weights (pinned revision) for the 4-bit load test.
# MAGIC Estimated cost: see docs/results/gpu_budget.json (`smoke`). **Requires the owner's explicit approval before running.**

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-gpu-train.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
from vincent import nb
from vincent.training.staged_qlora import dry_run_flag
ROOT = nb.setup()
DRY_RUN = dry_run_flag(nb.widget("DRY_RUN", "true"))          # fail-safe: only an explicit false/0/no disables
LOAD_32B = nb.widget("LOAD_32B", "false").strip().lower() in ("1", "true", "yes")
OUT = Path(nb.widget("OUT_DIR", str(ROOT / "runs" / "gpu_smoke")))
SMOKE = {"model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca", "steps": 30, "seq": 512}
BIG = {"model": "Qwen/Qwen3-32B", "revision": "9216db5781bf21249d130ec9da846c4624c16137"}
print(json.dumps({"DRY_RUN": DRY_RUN, "LOAD_32B": LOAD_32B, "smoke": SMOKE, "big": BIG}, indent=1))

# COMMAND ----------

if DRY_RUN:
    _plan = json.dumps({"dry_run": True, "would_run": ["env", "bf16_matmul", "sdpa", "bnb_nf4", "qlora_0.6b"] + (["load_32b_nf4"] if LOAD_32B else [])})
    try:
        dbutils.notebook.exit(_plan)   # noqa: F821 - Databricks builtin
    except NameError:
        print(_plan)
        raise SystemExit(0)

# COMMAND ----------

import torch
from vincent.licensing import check_student
for m in (SMOKE["model"], BIG["model"]):
    d = check_student(m, strict=True)
    assert d.allowed, f"licence gate: {d}"          # verified_on must be set by a human first
R = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available()}
assert R["available"], "no CUDA device"
p = torch.cuda.get_device_properties(0)
R.update(device=p.name, capability=list(torch.cuda.get_device_capability(0)), vram_gib=round(p.total_memory / 2**30, 2),
         arch_list=torch.cuda.get_arch_list())
R["sm120_in_torch_build"] = any(a.startswith("sm_120") for a in R["arch_list"])
print(json.dumps(R, indent=1))

# COMMAND ----------

def bench_matmul(n=8192, iters=20):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): a @ b
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    return round(2 * n ** 3 * iters / dt / 1e12, 1)
R["bf16_matmul_tflops_measured"] = bench_matmul()        # replaces the assumed --tflops in scripts/gpu_budget.py

from torch.nn.attention import SDPBackend, sdpa_kernel
q = torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
R["sdpa"] = {}
for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
    try:
        with sdpa_kernel(be):
            torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
        R["sdpa"][name] = "ok"
    except Exception as e:
        R["sdpa"][name] = f"{type(e).__name__}: {str(e)[:120]}"

import bitsandbytes as bnb
lin = bnb.nn.Linear4bit(4096, 4096, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
ref = x.detach().float() @ bnb.functional.dequantize_4bit(lin.weight.data, lin.weight.quant_state).float().t()
y = lin(x); y.sum().backward()
R["bnb"] = {"version": bnb.__version__, "nf4_forward_max_abs_err": float((y.float() - ref).abs().max()), "backward": x.grad is not None}
print(json.dumps(R, indent=1))

# COMMAND ----------

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)

def qlora_steps(spec, steps, seq):
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    model = AutoModelForCausalLM.from_pretrained(spec["model"], revision=spec["revision"], quantization_config=q4,
                                                 attn_implementation="sdpa", torch_dtype=torch.bfloat16, device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, target_modules="all-linear", task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    text = "Q: What is 17 * 23? A: 391. " * (seq // 8)
    batch = tok([text], return_tensors="pt", truncation=True, max_length=seq).to(0)
    losses, t = [], time.perf_counter()
    for _ in range(steps):
        out = model(**batch, labels=batch["input_ids"]); out.loss.backward(); opt.step(); opt.zero_grad()
        losses.append(round(out.loss.item(), 4))
    torch.cuda.synchronize()
    return {"losses_first_last": [losses[0], losses[-1]], "loss_decreased": losses[-1] < losses[0],
            "tokens_per_s": round(steps * batch["input_ids"].numel() / (time.perf_counter() - t), 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}

R["qlora_0.6b"] = qlora_steps(SMOKE, SMOKE["steps"], SMOKE["seq"])
print(json.dumps(R["qlora_0.6b"], indent=1))

# COMMAND ----------

if LOAD_32B:   # 4-bit load + a few training steps at 2k tokens: measures real VRAM vs docs/results/gpu_budget.json
    import gc; gc.collect(); torch.cuda.empty_cache()
    R["qlora_32b"] = qlora_steps(BIG, 3, 2048)
    R["qlora_32b"]["estimate_gib_r64_2k_ckpt"] = 32.3   # scripts/gpu_budget.py (unchunked loss), for comparison
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "gpu_smoke.json").write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
