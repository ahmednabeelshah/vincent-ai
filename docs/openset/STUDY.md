# OpenSet-LLM as a CPU coding backend for Vincent

Branch `research/openset-cpu-backend-20261223`. Free GitHub Actions CPU runners only (public repository, 4 vCPU, 16 GB RAM, about 114 GB free disk after cleanup, see `experiments/openset/results/probe.txt`). No external model API.

## Source inspection (opensetlabs/openset-llm, commit e817f14b, v0.3.8)

It is a patch set plus kernels on PrismML's llama.cpp fork (pin e3de7152), MIT licensed.

| Area | Where | What it does |
|---|---|---|
| Ternary weights and kernels | `kernels/ptq1-common.h`, `ptq1-panel.inc`, `ptq1-fast.inc`, `ptq1-vbmi.inc`, `ptq1-avx2.inc` | Decodes PrismML `PTQ1_0` trits (5 per byte) and repacks them into row panels for VNNI dot products |
| Quantization | file format only | It does not convert models. It reads files PrismML already ternarized |
| Attention | `kernels/attn-fast.inc`, patch 0008 | Fused streaming softmax attention, AVX-512 VNNI fast path |
| Compact KV cache | `kernels/kvq.h`, patch 0009 | 4, 5 or 6 bit K/V rows (`--kv8`, `--kv6`, `--kv5` are marked experimental and not exact) |
| Speculative decoding | patches 0003, 0005, `x1-q4k.inc` | MTP draft head, adaptive draft depth |
| Sessions | patches 0004, 0006, 0007, 0010 | Multistream, tool turn checkpoints, resume |
| Memory | `ptq1-common.h` repack at first use | Weights are copied into anonymous memory, so the model must fit in RAM |

Consequences:
- The kernels work only on `PTQ1_0` files. The largest published one is a 27B (Bonsai 2 / 2.5, base Qwen3.8-27B). OpenSet cannot go past 27B without new ternarized models.
- Because weights are repacked into RAM, OpenSet has no out of core path. Larger models use llama.cpp (tag b13639) with memory mapped weights (`LLAMA_ARG_REPACK=0`), which reads expert weights from disk on demand.

## Candidates

| Model | File | License | Decision |
|---|---|---|---|
| Bonsai 2 27B ternary (OpenSet) | 6.2 GB + 1.1 GB draft head | Apache 2.0 | Baseline |
| Qwen3-Coder-Next 80B A3B, ternary `UD-TQ1_0` | 18.9 GB | Apache 2.0 | Evaluate |
| Qwen3-Coder-Next 80B A3B, `Q4_K_M` | 48.5 GB | Apache 2.0 | Evaluate |
| gpt-oss-120b, `MXFP4` | 63.4 GB | Apache 2.0 | Speed and quality probe |
| Qwen3.8-Flash-Next 180B | 58 GB and up | Qwen Community License 1.0: separate license needed for AI work assistants | Excluded |
| DeepSeek V4-Flash 304B and larger | does not fit usefully | | Excluded |

Network streaming of weights was already measured as infeasible (`research/qwen3-coder-480b-streaming-20261219`, 190 s per token), so only local disk is used here.

## Method

- One throwaway runner per shard: build or install the engine, download the pinned file (SHA-256 checked), serve on 127.0.0.1, run `experiments/openset/harness.py`.
- Coding: OpenSet's `bench/problems_q160.jsonl` (HumanEval and MBPP), graded by its `bench/evaluate.py`. Temperature 0, 768 output tokens.
- `+repair`: one extra turn when the reply fails the examples printed in the problem statement. Hidden tests are never shown.
- Reasoning: OpenSet's `gsm8k.jsonl` (40). Tools: 5 single call cases. Agent: 5 bug fix tasks with hidden checks (`agent_tasks.py`).
- The job that executes model written code holds no write token. A separate job commits the receipts.

## Pilot, run 51219665162 (tiny sample, proves the pipeline, not quality)

Xeon 6975P-C, 4 threads.

| Arm | Coding | GSM8K | Tools | Agent | Output tok/s | Prompt tok/s | Peak RSS GiB (anonymous) |
|---|---|---|---|---|---|---|---|
| 27B ternary, OpenSet | 2/2 | 1/1 | 5/5 | 4/5 | 8.0 | 17.6 | 8.17 (7.42) |
| 80B ternary, llama.cpp | 2/2 | 1/1 | 5/5 | 5/5 | 4.64 | 18.1 | 14.08 (1.04) |
| 80B Q4_K_M, llama.cpp | 2/2 | 1/1 | 5/5 | 5/5 | 1.54 | 2.65 | 13.95 (0.85) |

The full run results are added below when the run completes.

## Use inside Vincent

- `vincent/agents/coding_loop.py`: tool calling agent (list, read, write, run tests).
- `vincent/serve/local_backend.py`: registry backend type `local`; `python3 -m vincent.serve.local_backend --root DIR "task"`.
- Start a server first: OpenSet `./serve --ctx 8192`, or `llama-server -m FILE --jinja --host 127.0.0.1 --port 8080`.
- The agent runs model written code. Use a throwaway container. There is no sandbox here.

## Limits

- GitHub Actions is used to test this project, not as a serving backend. Serving needs a machine you control with the RAM and disk above.
- Small benchmark sets; HumanEval and MBPP are public and may be in training data.

## Sandbox and self correction (2026-12-23)

- All model written code now runs only in `vincent/security/container_jail.py` (no network, read-only, no capabilities, uid 65534, limits; no host fallback). This replaces the "no sandbox" line above. Tests: run 51234611430, 11 passed.
- Full evaluation run 51229885016 started before the sandbox: it executes model code on throwaway runners without a write token but with network access.
- `vincent/agents/self_correct.py`: proposes a diff, accepted only if a fresh sandbox passes. Live 27B run 51235311312: seeded one-line bug fixed in 4 steps, 334 s, 1,442 completion tokens.
- Full 160 problem results: see the section below (run 51229885016, complete).

## DeepSeek V4.1 feasibility (2026-12-23, from Hugging Face listings, not run here)

- deepseek-ai/DeepSeek-V4.1-Flash: MIT, 763 billion parameters, 510 GB safetensors.
- Smallest GGUF files listed: 110.6 GB (ISTA-DASLab Engram IQ4_NL), 120.7 GB (same repo, IQ1_M), 233 GB (unsloth UD-IQ1_S).
- Free runner (probe 51218718979): 15 GiB RAM, about 114 GB free disk after cleanup, 154 to 389 MB/s reads.
- Judgment: not feasible on this budget. The smallest file is about 7 times RAM and nearly fills the disk. Not downloaded or benchmarked.

## Full run 51229885016 (complete, 2026-12-23)

Free GitHub runners, 4 threads, 16 GB RAM; the shards of one arm ran on different CPU models (AMD EPYC 7763, 9V45, 9V74 and Intel Xeon 6975P-C),
so speeds are indicative. Coding: OpenSet q160 (HumanEval and MBPP), temperature 0. Receipts: experiments/openset/results/51229885016/.

| Arm | Coding | +repair | GSM8K | Tools | Agent | Output tok/s | Prompt tok/s | s per problem | Peak anonymous RSS GiB |
|---|---|---|---|---|---|---|---|---|---|
| 27B ternary, OpenSet (with draft head) | 135/160 | 135 | 39/40 | 5/5 | 4/5 | 8.78 | 18.16 | 26.5 | 7.43 |
| 80B A3B ternary TQ1, llama.cpp | 129/160 | 130 | 36/40 | 5/5 | 5/5 | 4.76 | 13.68 | 47.4 | 1.35 |
| 80B A3B Q4_K_M, llama.cpp | 138/154 (6 not reached in time) | 139 | 30/32 | 5/5 | 5/5 | 0.93 | 1.24 | 307.2 | 0.72 |
| gpt-oss-120b MXFP4, llama.cpp | none finished | | 2/2 | | | 0.26 | 0.44 | | 0.34 (14.45 total, 15.0 M major faults) |

Paired coding comparison (passed problem ids):

- 27B and 80B TQ1: 13 problems only the 27B passed, 7 only the 80B TQ1 passed; union 142/160.
- 27B and 80B Q4_K_M: 12 only Q4_K_M, 9 only 27B (some of those 9 are among the 6 Q4_K_M did not reach); union 147/160.
- All three: union 147/160. The union is an oracle bound (it assumes a perfect choice of model per problem), not a measured system.

Conclusions on this hardware:

- The 27B ternary OpenSet backend stays the default: best speed (8.8 tok/s, about 12 times the 80B Q4_K_M) with coding within 3 problems of the
  best arm and the best GSM8K score.
- The 80B Q4_K_M is the most accurate coder per attempted problem (138/154) but at 0.93 tok/s and about 5 minutes per problem it is a batch or
  second opinion backend only. The 80B TQ1 is weaker than the 27B on coding and reasoning, using little anonymous memory (memory mapped
  experts) at 4.8 tok/s.
- gpt-oss-120b MXFP4 (63.4 GB) does not fit a 16 GB runner usefully: 0.26 tok/s with 15 million major page faults; no coding problem
  finished. Not usable here.
- Complementarity: the 27B and the 80B models fail different problems, so a selector (for example: 27B first, 80B Q4_K_M only when the 27B
  answer fails the visible examples) could approach the 147 union at a fraction of the Q4_K_M cost. That selector is a hypothesis; it would need
  its own pre-registered measurement before any claim.
- The repository stays public as instructed; Qwen3.8-Flash-Next stays excluded for its license; DeepSeek V4.1 stays infeasible on this budget.
