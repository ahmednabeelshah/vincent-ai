# Autonomous coding model evaluation — 2026-12-21

## Decision

**Provisional lead: Qwen3-Coder-30B-A3B-Instruct, GGUF Q4, served with ik_llama.cpp.**

This is the only candidate in the current shortlist with a credible, reproducible, CPU-only generation-speed measurement on a workstation with no accelerator and a memory footprint compatible with a plausible free CPU host. It measured 22.49 tok/s around 0.6K context, 17.43 tok/s around 4.4K, and 9.09 tok/s around 17.9K context; sustained long-output decode was 17.13, 12.95 and 6.93 tok/s respectively. The target of 5–10 tok/s is therefore demonstrated around 16K context, not at all prompt lengths. Cold TTFT at ~17.9K was ~697 seconds; warm prefix-cache TTFT was ~0.14 seconds. The CPU was a 14-core Xeon E5-2680 v4, 64 GB DDR4-2400 quad-channel; test container RAM cap ~31 GB; no GPU. The tested Q4 GGUF was 17,665,334,432 bytes (16.447 GiB loaded). This is a third-party reproducible benchmark, not a Vincent run. Its quality sample included one code-function task and arithmetic/retrieval; it is not an autonomous-repository benchmark. The run's sampling configuration had a documented override defect affecting quality, not speed.

**Do not yet call this the selected production model.** Selection is provisional until a bounded, same-host benchmark measures actual agent cycles, tool calls, GitHub tool integration and hidden-test pass rate. No weights have been downloaded for Vincent.

## Candidate comparison

| Candidate | Weight / RAM evidence | CPU generation evidence | Coding / agent evidence | Current decision |
|---|---|---|---|---|
| Qwen3-Coder-30B-A3B-Instruct | Q4 GGUF 17.665 GB on disk; 16.447 GiB loaded. 64 GB host / ~31 GB container cap in measured CPU case. Runtime/KV overhead still applies. | CPU-only ik_llama.cpp: 22.49 tok/s at ~0.6K, 17.43 at ~4.4K, 9.09 at ~17.9K. Long output at those depths: 17.13 / 12.95 / 6.93. | Coding-agent model; 256K native context; special function-call format. vLLM recipe says qwen3_coder parser is opt-in and not enabled in default benchmark presets. External CPU test passed a small function-coding task but not a full autonomous repo cycle. | **First bounded runtime candidate.** |
| Qwen3-Coder-Next 80B-A3B | Official GGUF Q4_K_M folder 48.4 GB; Q5_K_M 56.7 GB. Total 80B / 3B active, 512 experts, 10 activated incl. shared expert, 256K context. Needs full weights resident/accessible; active 3B does not mean 3B RAM. | A separate CPU-only BF16 report measured 7.59 tok/s on EPYC 9175F (16 cores) with 768 GB, 12-channel DDR5-6400, 16K context. This hardware is far above the available free CPU envelope. No verified free-host Q4 CPU result found. | Strongest official agent evidence in this shortlist: SWE-bench Verified 70.6–71.3 depending on scaffold; Terminal-Bench 2.0 34.2–36.2. Trained for tool use and recovery from execution failures. Results are not comparable to DavidAU's differently versioned benchmarks. | **Quality challenger, not first download.** Requires a free host with >=64 GB available RAM and >=60 GB free disk for Q4 plus overhead; >=96 GB RAM preferred. These are planning thresholds, not measured minimums. |
| DavidAU Qwen3.8-27B TURBO Fable Cold Fusion NEO-CODER MAX MTP | Exact Q4_K_M file 18 GB; Q5_K_M 20.7 GB; Q8_0 29.8 GB. | No independent CPU-only tokens/s or RAM benchmark located for this exact variant. | Model card reports 61.7 SWE-bench Pro, 73.0 Terminal-Bench 2.1, 42.3 NL2Repo-Bench, 42.2 DeepSWE 1.1 and 79.0 in-house QwenSWEBench. These are publisher-reported, use different benchmark versions/harnesses (including custom Claude Code scaffolds and long timeouts), and are not independently validated here. Do not compare these numbers directly with Qwen3-Coder-Next's official SWE-bench Verified / Terminal-Bench 2.0 scores. It advertises a coder-focused MTP variant and OpenAI-compatible llama.cpp integration. No independently verified tool-call reliability or GitHub task-cycle score located. | **Second challenger after 30B**, if Q4 runtime loads with >=32 GB RAM. No quality claims accepted until independently tested. |
| gpt-oss-20b MXFP4 | 20.9B total / 3.6B active; same CPU study as Qwen3-Coder-30B. | CPU-only ik_llama.cpp: 13.6 tok/s at ~0.6K and 10.9 at ~16K. | Same small external quality sample passed arithmetic and code-function tasks. Not coding-specialized; less direct evidence for long-horizon repo engineering. | **Fallback/control candidate**, not first choice. |

### Interpretation

- Parameter count is not a speed proxy for MoE: all expert weights must be available, while only selected experts are computed per token.
- CPU decode is mainly memory-bandwidth-bound; cold prompt prefill can dominate a multi-turn coding cycle. The measured 30B model took ~67 seconds to prefill ~4.4K tokens and ~697 seconds at ~17.9K. Reuse prefix caches and keep each tool turn's prompt delta small.
- Qwen3-Coder-Next's 3B active count does not make its 48.4 GB Q4 weight set fit a 30 GB RAM host.
- Do not use a 2-bit quant to force a fit. No quantization is approved until task-quality non-inferiority is measured against the selected baseline.
- The target is 5–10 effective generated tokens/second on a representative 4K–16K active context, plus a useful end-to-end task success rate inside a 15-minute default / 30-minute hard cap. A model that hits raw t/s but spends most of the cycle pre-filling, looping or failing tests is not selected.

## Free CPU deployment assessment

| Route | Verified allocation / limits | Fit |
|---|---|---|
| Databricks research-cpu-v1 | Connected Vincent capability reports CPU accelerator, environment v6, no paid compute, zero-timeout job support. It does not disclose CPU model, RAM, disk or bandwidth. | **Best controlled Vincent benchmark route**, subject to read-only hardware inventory and normal owner-reviewed CPU execution gates. Do not submit a model run until capacity preflight is READY and separately authorized. |
| Kaggle Notebooks CPU | Published docs: 4 CPU cores, 30 GB RAM, 20 GB auto-saved disk, up to 12 hours/session. | Qwen3-Coder-30B Q4 file alone is ~17.7 GB; only ~2.3 GB disk remains in 20 GB workspace before runtime/cache. RAM is tight and 4 cores are materially weaker than the 14-core reference. Not a reliable 5–10 tok/s candidate without measured proof. 80B Q4 cannot fit. |
| Google Colab Free | Free but hardware allocation is not guaranteed; usage limits fluctuate. Managed free runtime prohibits running a web UI as a service, remote-control use, and distributed workers. | Useful for an interactive notebook experiment only if the allocated RAM/disk is reported adequate. Not a persistent autonomous coding server. |
| Hugging Face Spaces CPU Basic | 2 vCPU, 16 GB RAM, 50 GB non-persistent disk; compute-backed Gradio/Docker Spaces require paid plans under current docs. | Too little RAM for 27B/30B Q4. Not a free always-on deployment. |
| Oracle Cloud Always Free Ampere A1 | Current Oracle docs show 2 OCPUs / 12 GB RAM (the older 4 OCPU / 24 GB allowance was reduced in June 2026); 200 GB block storage is shared across boot and data volumes. | Too little RAM for 27B/30B Q4; no route to 5–10 tok/s. Do not rely on old 4-core/24-GB blog posts. |
| GitHub Actions CPU | Ephemeral CI runner; suitable for benchmark harness, fixtures, static checks and lightweight model-independent tests, not hosting 18–57 GB weights or a persistent agent. | Keep as test/control plane only. |
| User local CPU | No verified CPU/RAM/disk inventory is recorded for the user. | Do not assume it can run any candidate. |

No multi-account resource pooling, hidden background workers, paid plan, GPU, or storage workaround is permitted.

## Bounded benchmark protocol — no model weights downloaded

### Stage 0: host and artifact preflight (no weights)
1. On the approved free CPU host, record CPU model, physical/logical cores, ISA flags, NUMA topology, RAM total/available, memory channels/speed where exposed, disk free bytes, filesystem type, and measured memory bandwidth.
2. Query model metadata only (repository, immutable revision, exact GGUF file names, file sizes, SHA-256, tokenizer/template, license). Do not fetch file payloads.
3. Require available RAM >= weight bytes + runtime reserve + configured KV cache reserve + 20% safety margin. Require disk >= weight bytes + one resumable staging copy + 10 GB working reserve. If unknown, HOLD.
4. Run llama.cpp/ik_llama.cpp build and CPU feature preflight using a tiny unrelated control model only if already available; no candidate model payload.
5. Record whether the candidate architecture and chat template are supported by the exact pinned runtime commit.

### Stage 1: bounded load and speed
After Stage 0 passes, download exactly one candidate and one quant, pinned by revision and SHA-256. First candidate is Qwen3-Coder-30B-A3B Q4; no parallel downloads.
- One process, batch 1, one sequence.
- Context cells: 512, 4,096 and 8,192 tokens; optional 16,384 only if prefill time and memory guards pass.
- Output: 128 tokens for warm-up; three measured repetitions of 256 tokens.
- Record model-load time, peak RSS, page faults, prompt tokens, prompt-eval tok/s, TTFT, generation tok/s, end-to-end latency, CPU utilization, disk reads, and exact runtime/model/quant hashes.
- Use median of 3 measured repetitions; preserve raw JSON/logs. Separate cold prompt from prefix-cache warm prompt. Reject truncation or context overflow.

### Stage 2: tool calling and autonomous coding (15-minute target, 30-minute hard stop)
Run a fixed, versioned, private fixture suite in a disposable workspace:
- 5 tasks: bug diagnosis/fix, feature implementation, failing-test repair, multi-file change, regression-safe refactor.
- Tool calls: read file, write patch, run allowlisted tests, inspect diff, and mocked GitHub get-file/create-branch/create-PR operations. No live GitHub write, secrets, production access or main branch.
- Max 8 model/tool turns per task; 5 minutes per task; 15 minutes suite target; 30-minute global hard stop.
- Tool-call score: valid schema, correct tool selection, valid arguments, no repeated/invalid calls, policy adherence.
- Self-correction score: initial test failure -> inspect feedback -> modify -> tests pass, within turn/time budget.
- Coding accuracy: hidden unit/integration tests, regression tests, diff scope, static checks and reviewer rubric. Do not score only on generated text.
- GitHub execution: score only correct tool request/arguments against a stubbed GitHub MCP adapter. Live PR creation is out of scope.
- Record task success, tests passed, regression count, tool-call errors, correction cycles, total tokens, effective t/s, TTFT, wall time, peak RAM and cache/disk I/O.

### Selection gate
A candidate must:
1. Load without swap thrash/OOM and remain within measured free capacity.
2. Sustain >=5 effective tokens/s on the target active context; 5–10 is the desired operating band.
3. Complete >=3/5 tasks and at least one multi-file task within the 15-minute target, with zero forbidden writes and no regression on passing tests.
4. Show valid tool-call behavior >=95% of tool requests and complete at least one test-feedback self-correction cycle.
5. Pass exact runtime/template compatibility and reproducible artifact-hash checks.

A candidate missing a gate is not selected. Compare candidates only on the same host, runtime, context cells, task fixtures, sampling settings and harness. Do not claim superiority from unlike published benchmark suites.

## Native training preparation
Continue independently. Preserve Qwen480 research, original BF16 assets, 617,426,443 semantic coefficients, 27 neural banks, 56 expansion blocks, 29 external dataset candidates, and the additive 360-row original dataset. Model selection is a separate inference/deployment decision; do not merge coding-model weights into Vincent or alter native checkpoints. No training, quality promotion, production activation or checkpoint mutation is authorized by this evaluation.

## Sources and evidence quality
- Qwen3-Coder-30B model card: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- CPU-only 30B study and raw results: https://github.com/Netstero/on-prem-llm-cpu/blob/main/docs/qwen3-coder-30b.md (84 rows, 3 reps; exact hardware and caveats recorded above).
- Qwen3-Coder-Next official card: https://huggingface.co/Qwen/Qwen3-Coder-Next
- Qwen3-Coder-Next GGUF Q4/Q5 sizes: https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF/tree/main
- Qwen3-Coder-Next technical report: https://arxiv.org/abs/2603.00729
- CPU-only BF16 80B report: https://loftllc.dev/en/docs/tech/llm-research/qwen3-coder-next-80b-three-mode-benchmark/
- DavidAU Fable Cold Fusion coder GGUF: https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF
- DavidAU Q4 file metadata: https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/tree/main
- Kaggle notebook limits: https://www.kaggle.com/docs/notebooks
- Colab free-tier restrictions: https://research.google.com/colaboratory/faq.html
- Hugging Face Spaces hardware: https://huggingface.co/docs/hub/spaces-overview
- Oracle Always Free compute limits: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm

Evidence labels: measured CPU speed = third-party machine-specific; model quality = official or publisher benchmark unless explicitly stated; tool calling/GitHub integration/self-correction = unmeasured for Vincent until Stage 2. This document is a research selection and bounded test plan, not an execution approval.