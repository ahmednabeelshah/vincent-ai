# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 10 - Staged QLoRA (SFT -> RFT -> GRPO), Qwen3-32B on RTX PRO 6000 Blackwell (96 GB)
# MAGIC One task per stage (see `scripts/staged_qlora.py plan` -> `databricks_job_*gpu.json`). Code path: `vincent/training/staged_qlora.py`.
# MAGIC
# MAGIC **Safety defaults:** `DRY_RUN=true` prints the plan, memory estimates and gate report and exits. Real training needs
# MAGIC `DRY_RUN=false` AND every gate passing (licence verified_on, decontaminated data, regression evidence, approval token).
# MAGIC Runbook: `docs/runbooks/staged_qlora_rtxpro6000.md`.

# COMMAND ----------

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # repo root when the notebook lives in <repo>/notebooks
from vincent import nb
ROOT = nb.setup()
DRY_RUN = __import__("vincent.training.staged_qlora", fromlist=["x"]).dry_run_flag(nb.widget("DRY_RUN", "true"))   # fail-safe: only an explicit false/0/no disables
STAGE = nb.widget("STAGE", "sft")
print("repo:", ROOT, "| DRY_RUN:", DRY_RUN, "| STAGE:", STAGE)

# COMMAND ----------

import yaml
from vincent.training import staged_qlora as SQ
cfg = yaml.safe_load((ROOT / "configs/staged_qlora_rtxpro6000.yaml").read_text())
print(json.dumps(SQ.plan(cfg)["memory"]["grpo"], indent=1))

# COMMAND ----------

if DRY_RUN:
    _result = json.dumps({"dry_run": True, "stage": STAGE})
    try:
        dbutils.notebook.exit(_result)   # noqa: F821 - Databricks builtin
    except NameError:                    # outside Databricks: stop here, nothing below may run
        print(_result)
        raise SystemExit(0)

# COMMAND ----------

# Below runs ONLY with DRY_RUN=false. Gates are re-checked here from the staged data; run_staged refuses if any fails.
from vincent.training.hf import HFCodec, HFTrainConfig, load_model
from vincent.verifiers import verify as run_verifier
data_root = Path(cfg["data"]["root"])
rows = lambda n: [json.loads(x) for x in (data_root / cfg["data"][n]).read_text().splitlines() if x.strip()]   # noqa: E731
train, rl, holdout = rows("train"), rows("rl_prompts"), rows("holdout")
reg_path = nb.widget("REGRESSION_EVIDENCE", "")
gates = SQ.check_gates(cfg, train_rows=train, holdout_rows=holdout,
                       regression_evidence=json.loads(Path(reg_path).read_text()) if reg_path else None,
                       approval_token=nb.widget("APPROVAL_TOKEN", "") or None)
print(json.dumps(gates, indent=1, default=str))
hcfg = HFTrainConfig(base_model=cfg["student"], spec=cfg["spec"], method="qlora", lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                     max_len=cfg["max_len"], grad_ckpt=cfg["grad_ckpt"], lora_targets=cfg["lora_targets"])
model, tok = load_model(hcfg)
codec = HFCodec(tok, cfg["max_len"])
by_prompt = {r["prompt"]: r for r in rl + holdout}
verify = lambda p, c: run_verifier(by_prompt[p]["verifier"], c, {k: by_prompt[p][k] for k in ("gold", "tests", "constraints") if k in by_prompt[p]}).ok  # noqa: E731
def eval_fn(m):
    outs = codec.generate(m, [r["prompt"] for r in holdout], 1024, 0.0, 1)
    return {"acc": sum(verify(r["prompt"], o[0]) for r, o in zip(holdout, outs)) / max(1, len(holdout))}
report = SQ.run_staged(cfg, model, codec, [(r["prompt"], r["response"]) for r in train], [r["prompt"] for r in rl], verify,
                       eval_fn, Path(cfg["checkpoint_dir"]), gates, dry_run=False, regression_tol=cfg["regression_tol"], only=STAGE)
print(json.dumps(report, indent=1, default=str)[:20000])
