#!/usr/bin/env python3
"""Generate Databricks source-format notebooks (notebooks/*.py) from the cell lists below. Re-run after editing."""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks"
HEAD = '''# Databricks notebook source
# MAGIC %md
# MAGIC # {title}
# MAGIC {desc}
# MAGIC
# MAGIC **Safety defaults:** `DRY_RUN=true` (plans + estimates only: no downloads, no GPU training, no paid API calls).
# MAGIC Set `DRY_RUN=false` only after you have authorised the spend.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-gpu.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # repo root when the notebook lives in <repo>/notebooks
from vincent import nb
ROOT = nb.setup()
DRY_RUN = nb.flag("DRY_RUN", "true")
print("repo:", ROOT, "| DRY_RUN:", DRY_RUN)
'''

NB = {
"00_env_check": ("Vincent 00 - environment check & calibration",
 "Verifies the GPU, library versions, license gate, runs the unit tests and **measures** matmul TFLOPS to calibrate the estimator's MFU assumption.",
 ['''import torch, subprocess
try: print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
except FileNotFoundError: print("nvidia-smi not found (CPU-only machine)")
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| bf16", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), "GB")''',
  '''# measured bf16 matmul throughput (seconds of GPU time; skipped in DRY_RUN)
if torch.cuda.is_available() and not DRY_RUN:
    import time
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.time(); n = 20
    for _ in range(n): a @ b
    torch.cuda.synchronize(); dt = time.time() - t
    print("measured bf16 TFLOPS:", round(2 * 8192**3 * n / dt / 1e12, 1), "-> set peak_tflops in estimator calls accordingly")''',
  '''# unit tests (CPU part) + license gate
import subprocess
if nb.flag("RUN_TESTS", "false"):
    r = subprocess.run(["python", "-m", "pytest", "-q", "-x", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT); print(r.stdout[-1500:])
from vincent import licensing
for m in ["Qwen/Qwen3-32B", "Qwen/Qwen3-30B-A3B"]:
    print(m, licensing.check_student(m, strict=True))   # False until a human sets verified_on in licenses.yaml''',
  '''from vincent.training.estimator import SPECS, TrainPlan, estimate_memory, estimate_time, max_micro_batch
for name in ["Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Qwen3-30B-A3B"]:
    for method in ["lora", "qlora"]:
        plan = TrainPlan(method=method, seq_len=4096)
        m = estimate_memory(SPECS[name], plan); print(name, method, m["gb"]["total"], "GB fits" if m["fits"] else "GB NO FIT", "| max micro-batch", max_micro_batch(SPECS[name], plan))''']),
"01_data_build": ("Vincent 01 - verified dataset build",
 "Streams synthetic verified data through dedupe -> decontamination -> objective verification -> quality scoring. Resumable: re-run to continue after an interruption.",
 ['''from vincent.datafactory import synth, process, Decontaminator
from vincent.evalab import build_suite
N = int(nb.widget("N_EXAMPLES", "20000")); OUT = nb.widget("OUT_DIR", "/Volumes/main/vincent/data" if not DRY_RUN else str(ROOT / "runs" / "data"))
dc = Decontaminator(8); dc.add_tasks(build_suite(200, seed=1_000_003))          # eval prompts are never trained on
print("indexed eval n-grams:", len(dc.index))''',
  '''stats = process(synth.generate(N, langs=["en","es","fr","de","pt","it","ur","ar","zh","hi"]), OUT, decon=dc, min_quality=0.8)
print(json.dumps(stats, indent=1)); print("accepted file:", Path(OUT) / "accepted.jsonl")''',
  '''# OPTIONAL teacher expansion (paid API calls): disabled unless ALLOW_API_CALLS=true AND the license gate passes in strict mode.
if nb.flag("ALLOW_API_CALLS", "false"):
    from vincent.training.distill import APITeacher, collect_api_data
    raise SystemExit("wire your teacher callables here (see notebooks/03_distill)")
else:
    print("API teacher expansion skipped (ALLOW_API_CALLS=false)")''']),
"02_sft_qlora": ("Vincent 02 - SFT with QLoRA (Qwen3-32B)",
 "Preflight memory check, license gate, then resumable QLoRA SFT. Use `configs/smoke_qwen3_0p6b.yaml` first to validate the path cheaply.",
 ['''import yaml
from vincent.training import jobs
CFG = nb.widget("CONFIG", "configs/sft_qwen3_32b_qlora.yaml")
cfg = yaml.safe_load((ROOT / CFG).read_text()); print(json.dumps(cfg, indent=1)[:1200])''',
  '''res = jobs.run_sft(cfg, dry_run=DRY_RUN)       # DRY_RUN: license + memory/time plan only
print(json.dumps(res, indent=1, default=str))''']),
"03_distill_multi_teacher": ("Vincent 03 - multi-teacher distillation data",
 "Parallel frozen API teachers (license-gated) -> cross-verification (verifier, else teacher consensus) -> distillation set. Token-level KD is available when teachers are local models (`vincent.training.distill.kd_loss_fn`).",
 ['''from vincent.training import distill
from vincent import licensing
TEACHERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B"]       # must exist in licenses.yaml with output_distillation: allowed
print([licensing.check_teacher(t, strict=True) for t in TEACHERS])''',
  '''prompts = [json.loads(l)["prompt"] for l in open(nb.widget("PROMPTS", str(ROOT / "runs/data/accepted.jsonl")))][:int(nb.widget("N_PROMPTS", "200"))] if not DRY_RUN else ["demo prompt"]
if DRY_RUN:
    teachers = [distill.APITeacher("tiny-local-test", lambda p: "stub-answer")]*2     # mock teachers, no network
else:
    import os, urllib.request
    def make_teacher(model_id, endpoint):
        def call(p):  # Databricks Foundation Model API (paid): reads token from the environment, never logged
            req = urllib.request.Request(f"{os.environ['DATABRICKS_HOST']}/serving-endpoints/{endpoint}/invocations",
                  json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":1024}).encode(),
                  {"Authorization": "Bearer " + os.environ["DATABRICKS_TOKEN"], "Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
        return distill.APITeacher(model_id, call)
    teachers = [make_teacher("openai/gpt-oss-120b", "databricks-gpt-oss-120b"), make_teacher("Qwen/Qwen3-30B-A3B", "databricks-qwen3-next-80b-a3b-instruct")]
out = distill.collect_api_data(teachers, prompts, min_agree=2, strict_license=not DRY_RUN)
print(out["stats"], "calls:", out["calls"])''']),
"04_dpo": ("Vincent 04 - DPO on verifier-labelled preferences", "Preferences come from verified-vs-failed samples (never from an LLM judge alone).",
 ['''import yaml
from vincent.training import jobs
cfg = yaml.safe_load((ROOT / nb.widget("CONFIG", "configs/dpo_qwen3_32b_qlora.yaml")).read_text())
print(json.dumps(jobs.run_dpo(cfg, dry_run=DRY_RUN), indent=1, default=str))''']),
"05_grpo_rlvr": ("Vincent 05 - GRPO / RLVR", "Group-relative policy optimisation with programmatic verifiers (math/code/instruction) as the reward. Rollouts use HF generate; for throughput run vLLM rollouts.",
 ['''import yaml
from vincent.training import jobs
cfg = yaml.safe_load((ROOT / nb.widget("CONFIG", "configs/grpo_qwen3_32b_qlora.yaml")).read_text())
print(json.dumps(jobs.run_grpo(cfg, dry_run=DRY_RUN), indent=1, default=str))''']),
"06_merge": ("Vincent 06 - model merging (SLERP / TIES / DARE)", "Merges only compatible checkpoints (same keys + shapes). Evaluate every merge with notebook 08 before adopting it - cross-task merges can fail (see docs/results).",
 ['''from vincent.training import jobs
cfg = {"method": nb.widget("METHOD", "ties"), "base": nb.widget("BASE", "Qwen/Qwen3-32B"),
       "models": nb.widget("MODELS", "/Volumes/main/vincent/models/a,/Volumes/main/vincent/models/b").split(","),
       "out": nb.widget("OUT", "/Volumes/main/vincent/models/merged"), "density": 0.5, "lam": 1.0}
print(jobs.run_merge(cfg, dry_run=DRY_RUN))''']),
"07_hpo": ("Vincent 07 - hyper-parameter search (successive halving)", "Searches lr (and LoRA rank/alpha for a GPU proxy) with a short budget. The default PROXY=tinylm objective is CPU-only and trains the repo TinyLM on a verifiable task; only lr transfers from it. Resumable study log.",
 ['''from vincent.training import hpo
space = {"lr": ("log", 5e-5, 1e-3), "r": ("choice", [16, 32, 64]), "alpha_mult": ("choice", [1, 2])}
PROXY = nb.widget("PROXY", "tinylm")
def objective(c, budget):
    if DRY_RUN:  # deterministic stand-in so the search logic can be inspected for free
        import math; return -abs(math.log10(c["lr"]) + 3.5) - 0.001 * abs(c["r"] - 32)
    if PROXY != "tinylm":
        raise ValueError("only PROXY=tinylm (CPU) is wired; run notebook 02 for a GPU proxy and pass its eval accuracy")
    from vincent.training import recipes as R, tasks   # CPU proxy: train TinyLM for `budget` steps, return held-out accuracy
    model = R.fresh(seed=0)
    R.sft(model, tasks.make("+", 256, 0, hi=9), steps=int(budget), lr=float(c["lr"]), bs=32)
    return R.acc(model, "+", n=100)   # note: r and alpha_mult are LoRA-only and do not apply to this proxy
print(hpo.successive_halving(objective, space, n_configs=12, min_budget=50, max_budget=450, log_path=ROOT / "runs/hpo_study.jsonl"))''']),
"08_eval": ("Vincent 08 - evaluation lab, regression gate, promotion", "Runs the synthetic suites (and any local benchmark jsonl you register) against a model served by the Vincent API / vLLM, compares to the baseline run, gates promotion.",
 ['''from vincent.evalab import build_suite, run_eval, regression_gate
from vincent.evalab.mocks import NoisyOracle
from vincent.serve.backends import UpstreamBackend
from vincent.evalab.runner import Generation
tasks = build_suite(int(nb.widget("N_PER_DOMAIN", "50")), split="heldout")
class Served:
    def __init__(self, base, model, key=""): self.b, self.name = UpstreamBackend(base, model, key), model
    def generate(self, t):
        import time; t0 = time.time(); r = self.b.generate([{"role":"user","content":t.prompt}], 512, 0.0)
        return Generation(r["text"], r["prompt_tokens"], r["completion_tokens"], time.time() - t0)
model = NoisyOracle(0.5) if DRY_RUN else Served(nb.widget("ENDPOINT", "http://127.0.0.1:8000/v1"), nb.widget("SERVED_MODEL", "vincent"))
res = run_eval(model, tasks, ROOT / "runs/eval_candidate.jsonl")
print({k: res[k] for k in ("model", "n", "overall_acc", "macro_acc", "latency_p50_s", "tokens_per_correct")}); print({d: round(v["acc"], 3) for d, v in res["domains"].items()})''']),
"09_serve": ("Vincent 09 - serve Vincent-1 (OpenAI-compatible)", "Starts vLLM on the GPU node and the Vincent API in front of it (auth, versioning, reasoning_effort, streaming). Once running, Vincent needs no external proprietary API.",
 ['''MODEL_PATH = nb.widget("MODEL_PATH", "/Volumes/main/vincent/models/vincent-1-v1")
cmd_vllm = f"python -m vllm.entrypoints.openai.api_server --model {MODEL_PATH} --served-model-name vincent --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000"
cmd_api = "VINCENT_MODELS_FILE=models.yaml uvicorn vincent.serve.app:app_from_env --factory --host 0.0.0.0 --port 8080"
print(cmd_vllm); print(cmd_api)
if not DRY_RUN:
    import subprocess, os
    assert os.environ.get("VINCENT_API_KEY"), "set VINCENT_API_KEY (secret scope) before serving"
    subprocess.Popen(cmd_vllm.split()); subprocess.Popen(cmd_api, shell=True, cwd=ROOT)''']),
}


def render(name, title, desc, cells):
    out = HEAD.format(title=title, desc=desc)
    for c in cells:
        out += "\n# COMMAND ----------\n\n" + c.strip("\n") + "\n"
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, (title, desc, cells) in NB.items():
        (OUT / f"{name}.py").write_text(render(name, title, desc, cells))
    print("wrote", len(NB), "notebooks to", OUT)
