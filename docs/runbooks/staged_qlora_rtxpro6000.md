# Runbook: staged QLoRA (SFT -> RFT -> GRPO), Qwen3-32B on Databricks RTX PRO 6000 Blackwell (96 GB)

Status: **prepared, never executed on a GPU.** Everything below was exercised only in dry-run mode and through a CPU
smoke of the same code path on a randomly initialised tiny Qwen3 (LoRA fp32; NF4/bitsandbytes not exercised).
Memory numbers are estimates from `vincent/training/gpu` (spec-sheet values and formulas calibrated on tiny CPU models).

## Pieces

| What | Where |
|---|---|
| Pipeline code (stages, gates, checkpoint/resume, eval hooks, regression stop) | `vincent/training/staged_qlora.py` |
| Config | `configs/staged_qlora_rtxpro6000.yaml` |
| CLI: `memory`, `plan`, `smoke` | `scripts/staged_qlora.py` |
| Databricks notebook (one task per stage, `DRY_RUN` widget, fail-safe) | `notebooks/10_staged_qlora.py` |
| Memory table | `docs/results/qlora_rtxpro6000_memory.json` |
| Tests | `tests/test_staged_qlora.py`, `tests/test_grpo_correctness.py` |

## Memory estimates (Qwen3-32B, NF4 base, bf16 compute, fp32 LoRA on all linear layers, AdamW, per GPU)

| LoRA r | seq | grad ckpt | micro-batch | est. GiB | fits 96 GB |
|---|---|---|---|---|---|
| 16 | 4096 | full | 1 | 32 | yes |
| 64 | 4096 | full | 1 | 38 | yes |
| 64 | 4096 | full | 4 | 62 | yes |
| 64 | 8192 | full | 1 | 46 | yes |
| 64 | 8192 | full | 4 | 94 | no (0.95 x VRAM limit) |
| 64 | 16384 | full | 1 | 62 | yes |
| 64 | 4096 | none | 1 | 132 | no |
| 128 | 8192 | full | 1 | 55 | yes |

Without gradient checkpointing nothing beyond 2k tokens fits. Multi-GPU: data parallel (each GPU holds the ~21 GiB
4-bit base), so the per-GPU numbers are unchanged; FSDP + QLoRA (zero=3 rows in the JSON) cuts the base to ~6 GiB per
GPU on 4 GPUs but needs bitsandbytes `bnb_4bit_quant_storage=bfloat16` support verified first. The cards have no
NVLink, so gradient all-reduce goes over PCIe (link bandwidth in `gpu/hw.py` is low-confidence).

GRPO also needs the rollout KV cache (64 layers x 8 KV heads x 128 x 2 x bf16 = 256 KiB/token), which the training
estimate does not include:

| r | max_new | P x G | train step | KV | peak | fits |
|---|---|---|---|---|---|---|
| 64 | 1024 | 8 x 8 | 34 | 32 | 62 | yes |
| 64 | 4096 | 8 x 8 | 40 | 80 | 110 | **no**: use 4 x 8 or generate in chunks |
| 64 | 4096 | 4 x 8 | 40 | 40 | 70 | yes |

The reference policy is the same network with adapters disabled, so no second copy of the base.

## Gates (all must pass; fail closed)

1. **Licence**: `licenses.yaml` entries for `Qwen/Qwen3-32B` (and any teacher) with `verified_on` set by a human
   (strict mode). Currently null, so every plan reports `launchable: false`.
2. **Decontamination**: `train_guard.contamination` on train vs holdout and the benchmark references: no exact or
   near-duplicate leaks, no 8-gram benchmark overlap.
3. **Regression evidence**: JSON with `"pass": true` from the seed-level regression gate
   (`vincent.improve.crossseed.seed_level_gate` / promotion evidence).
4. **Human approval**: operator approval token.
5. In-pipeline: after each stage the holdout eval must not drop more than `regression_tol` (0.01) vs the previous
   stage, or the pipeline stops and the stage is not marked done.

## Operator steps

1. Prepare and verify data locally:
   `python scripts/databricks_bench.py train-prep --prepared <dir> --config configs/sft_qwen3_32b_qlora.yaml --out <dir>/prep`.
   Produce `train.jsonl` (prompt, response, verifier, gold|tests, source), `rl_prompts.jsonl`, `holdout.jsonl`.
2. Fill `verified_on` in `licenses.yaml` for the student (human action; record who checked the licence and when).
3. Plan: `python scripts/staged_qlora.py plan --prepared <dir> --out <dir>/plan --regression-evidence <gate.json> --approval-token <token>`.
   Exit 0 means every gate passed; exit 2 lists the failed gates. Outputs: `plan.json`, `data_manifest.json` (SHA-256
   per file), `databricks_job_1gpu.json`, `databricks_job_4gpu.json`.
4. Stage the data to the Unity Catalog volume (`databricks fs cp <dir>/train.jsonl dbfs:/Volumes/main/vincent/data/staged/` ...),
   then recompute the SHA-256 of the staged copies and compare with `data_manifest.json`.
5. Fill the `<OPERATOR: ...>` placeholders in the job JSON (ML GPU runtime with CUDA >= 12.8 for sm_120, RTX PRO 6000
   node type, approval token, regression-evidence path). Check `torch.cuda.get_device_capability() == (12, 0)` and
   that `bitsandbytes` loads a 4-bit layer on the node (run `notebooks/00_env_check.py`).
6. Create the job **with `DRY_RUN=true`** (`databricks jobs create --json @databricks_job_1gpu.json`) and run it once:
   each task prints the plan, GRPO memory and exits.
7. Only after sign-off, set `DRY_RUN=false` in the three tasks and run. Tasks are chained (sft -> rft -> grpo) and
   retried up to 2 times; a retried or re-run task resumes from the newest SHA-verified checkpoint in
   `checkpoint_dir/<stage>/` (corrupt newest files are skipped) and skips stages marked `DONE`.
8. Watch `grpo` logs: `kl` per iteration (stop at 0.5), `frac_pos`, reward. If the KL stop fires, lower lr or raise beta
   before re-running; on the tiny model lr 5e-4 always tripped the stop and 1e-4 did not.
9. The final adapter is a candidate only: promote it through the regression gate and `scripts/approve_promotion.py`.

## CPU smoke (what was actually run)

`OMP_NUM_THREADS=1 nice -n 10 /opt/vvenv/bin/python scripts/staged_qlora.py smoke --out <dir>` builds a random 2-layer
Qwen3 with transformers, attaches peft LoRA, passes the real gate checks (with a test licence registry), runs
SFT -> RFT -> GRPO through `run_staged`, simulates a preemption mid-SFT and resumes in a fresh model from the checkpoint.
It proves the plumbing, not capability; the 4-bit path cannot run on CPU.

## Phase-6 audit additions (CPU-tested, `tests/test_qlora_audit.py`)

- **Data path:** `HFCodec` appends exactly one EOS and raises `SequenceTooLong` instead of silently training on a cut
  answer; drop rows explicitly with `HFCodec.filter_pairs` (jobs do this and report `dropped_too_long`).
- **Contamination:** `train_guard.guard_training_rows` runs inside `run_staged` (gold, RL prompts, self-generated RFT
  rows) and `jobs.run_sft/run_dpo/run_grpo` before weights load; any match with holdout prompts or eval references raises.
- **Recovery:** checkpoints carry optimizer, RNG (torch/CUDA/Python), data position, SHA-256 sidecar and `config_hash`;
  SIGTERM saves; a hash-mismatched newest file falls back to the previous one; resuming under a different config raises
  `ConfigMismatch` (use a fresh `checkpoint_dir`). GRPO resume restores the rollout generator and band-filter rates.
- **Serving:** `vllm_serving` sets `--max-lora-rank` from the adapter (vLLM's default 16 rejects r=64).
- **Pins:** after A1 passes, on the GPU node: `python -m vincent.training.lockfile freeze --out requirements-gpu-train.lock`
  and commit; `python -m vincent.training.lockfile check requirements-gpu-train.lock` fails while placeholders remain.
