# A0 (licence approval) and A1 (GPU smoke test): manual execution guide

The owner runs both steps by hand. The agent launched nothing.

## A0: human licence approval (free, about 10 minutes)

The training gate (`vincent/licensing.py`, strict mode) refuses any model whose `licenses.yaml` entry has `verified_on: null`. Only a human may set it.

### 1. Read the official licence and model pages

Every link below was checked on 2026-12-08 and returned HTTP 200. The revisions are the commits that the notebook and configs pin.

| Model | Model page | LICENSE at the pinned revision | Files at the pinned revision |
|---|---|---|---|
| Qwen/Qwen3-0.6B (smoke test) | https://huggingface.co/Qwen/Qwen3-0.6B | https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE | https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca |
| Qwen/Qwen3-32B (target) | https://huggingface.co/Qwen/Qwen3-32B | https://huggingface.co/Qwen/Qwen3-32B/blob/9216db5781bf21249d130ec9da846c4624c16137/LICENSE | https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137 |
| Apache License 2.0 (reference text) | https://www.apache.org/licenses/LICENSE-2.0 | | |

What the agent found, for you to confirm:

- Both models declare `license: apache-2.0` and are **not gated**.
- Both LICENSE files are byte-identical (sha256 `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`).
- That file is the Apache-2.0 text with one difference: the copyright line reads `Copyright 2024 Alibaba Cloud`.

Points to check for Vincent's use:

- **Training:** fine-tuning and redistributing derived weights is permitted.
- **Attribution:** keep the LICENSE file and copyright notice in any distribution.
- **Modified files:** state in modified files that they were changed (Apache-2.0 §4).
- **Trademarks:** the licence grants no trademark rights (§6), so do not call the product "Qwen".
- **Wider obligations:** confirm your organisation has no other obligations, such as export rules or Databricks terms.

### 2. Record the approval

Edit `licenses.yaml`. For **each** of `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-32B`, replace `verified_on: null` with the date you read the terms, and add your name:

```yaml
    verified_on: 2026-12-08        # the date YOU read the licence
    verified_by: "<your name>"
```

Do not change `revision`. If you approve a different revision, re-read the LICENSE at that revision.

### 3. Confirm the gate opens (no GPU needed)

```bash
python -c "from vincent.licensing import check_student as c; print(c('Qwen/Qwen3-0.6B', strict=True)); print(c('Qwen/Qwen3-32B', strict=True))"
```

Both lines must show `allowed=True`. Commit the change with a message such as `A0: licence approval by <name>`.

## A1: GPU smoke test (about 10–15 minutes of GPU time; about 25–35 minutes with the 32B test)

### Notebook

`notebooks/vincent_gpu_smoke_rtxpro6000.ipynb` is a self-contained Databricks notebook; it does not import from the repository. Regenerate it with `python scripts/build_smoke_notebook.py`. Download it from GitHub on branch `dev/verified-coding-agent`: open the file and choose "Download raw file".

### Cluster

- Single node with 1× NVIDIA RTX PRO 6000 Blackwell (96 GB).
- Databricks ML GPU runtime, Python ≥ 3.10.
- Auto-termination at **30 minutes**.
- About 150 GB of local disk if `LOAD_32B=yes` (the Qwen3-32B bf16 download is about 65 GB).

### Steps

1. In the workspace, choose Import, select the `.ipynb`, and attach it to the cluster.
2. Run cell 1 (`%pip install …`) and cell 2 (Python restart).
3. Run cell 3 once to create the widgets. Then set them:

   | Widget | Value | Meaning |
   |---|---|---|
   | `RUN` | `yes` | Without it, every stage skips (dry run). |
   | `LICENSE_ACK` | `<your name> <YYYY-MM-DD>` | Confirms A0 was completed. |
   | `LOAD_32B` | `no` for the first run, `yes` for the second | The 32B test downloads about 65 GB. |
   | `MAX_MINUTES` | `20` (`45` with `LOAD_32B=yes`) | Hard wall-clock cap. |
   | `STEP_TIMEOUT_S` | `60` | Any training step slower than this stops the run. |
   | `VRAM_STOP_FRACTION` | `0.95` | Stops if reserved VRAM exceeds this share of the card. |
   | `ALLOW_OTHER_GPU` | `no` | Stops on any GPU other than an RTX PRO 6000 Blackwell (sm_120). |

4. Choose Run all.

### Automatic stopping conditions

Every later stage is skipped as soon as any of these happens:

- `RUN` is not set, or `LICENSE_ACK` is empty.
- No CUDA device is visible, or the GPU is not an RTX PRO 6000 with compute capability 12.0.
- A package is missing, torch has no sm_120 kernels, or bitsandbytes is older than 0.50.2 or has no sm_120 kernels.
- SDPA attention fails, or the NF4 relative error exceeds 2%.
- The wall-clock budget is not enough for the next stage.
- During training: a loss becomes NaN or infinite, a step exceeds `STEP_TIMEOUT_S`, reserved VRAM exceeds `VRAM_STOP_FRACTION`, or the small model's loss does not decrease.

The **final cell always runs**. It prints one JSON report:

- `verdict`: `PASS`, `FAIL` or `DRY_RUN`.
- `stopped_reason`.
- `checks`.
- `measured`: bf16 TFLOPS, QLoRA tokens/s, peak VRAM, and the 32B peak against the estimate.
- Full per-stage details.

**Terminate the cluster** after the final cell; auto-termination is only the backstop.

### Bring the results back

Save the JSON as `runs/gpu_smoke/gpu_smoke.json` and recompute the budget from the measured throughput:

```bash
python scripts/gpu_budget.py --tflops <measured bf16_matmul_tflops> --usd-per-gpu-hour <your rate> --out docs/results/gpu_budget.json
```

The agent then compares measured peak VRAM with the estimates (30.1 / 32.3 / 34.4 GiB for r64 at 2k tokens) and recalibrates.

### What the agent verified on CPU

This is all that was verified without a GPU:

- The notebook is valid nbformat 4 and every cell compiles.
- By default it does nothing (`DRY_RUN`).
- Without `LICENSE_ACK` it does nothing.
- With no GPU present it stops at hardware detection, skips every later stage, and the final cell still reports (`tests/test_smoke_notebook.py`).

The GPU code paths themselves, the kernel checks and QLoRA steps, have **not** been executed anywhere.
