# Vincent: seven-model comparative campaign
## Scope and evidence
Prior benchmark 50672092314 (7B+Aider 3/3, 5.081828486 decode tok/s; 3B+Aider 1/3; both direct diff routes 0/3) is historical only. Real security tasks 50674295242 and 50707142466 timed out; staged 50709338470 failed verification despite two completed model calls. Result and checkpoint hashes are in AGENTS.md/HANDOFF.md. No verified genuine PR yet. Do not repeat previous runs.

## Initial hardware admission
The previous actual GitHub CPU allocation showed 15,778,037,760 available bytes and 91,072,483,328 free disk bytes. Reviewed admission ceiling is min(13 GiB, 85% available, available minus 2 GiB), not the full runner allocation. Campaign also reserves 2 GiB inside that ceiling for context/runtime and 8 GiB free disk for working files. Actual final admission is remeasured on each runner. File sizes are not RSS predictions; load can still fail. No model is admitted on a theoretical speed estimate.

| Candidate | Public metadata, approximate disk | Compatible methods to investigate | Initial status before new runner receipt |
|---|---:|---|---|
| Qwen2.5-Coder 7B | 4.7 GB Q4_K_M | Ollama, llama.cpp GGUF | Prior verified fixture baseline; real task failed |
| Qwen2.5-Coder 14B | 9.0 GB Q4_K_M | Ollama, llama.cpp GGUF | Plausibly fits, pending live preflight/load |
| DeepSeek-Coder-V2-Lite-Instruct | 8.9 GB Q4_0 | Ollama, llama.cpp DeepSeek2 GGUF; Q4_K_M if capacity/metadata verified | Plausibly fits |
| GPT-OSS 20B | ~13 GB MXFP4 | Ollama, llama.cpp/ik_llama.cpp native MXFP4, supported CPU build | Likely exceeds reserve; exact manifest required |
| Qwen3-Coder 30B-A3B | Q4 17.7–18.6 GB | Ollama and llama.cpp/ik_llama.cpp; Q2_K 11.259 GB metadata only, quality loss | Q4 exceeds cap; low-bit not established |
| DavidAU Qwen3.8-27B NEO-CODER-MAX-MTP | Q4_K_M ~18 GB | Exact GGUF revision; llama.cpp with architecture/template/MTP support checked | Q4 exceeds cap; lower quant/runtime not yet validated |
| Qwen3-Coder-Next 80B-A3B | Q4 GGUF 48.4 GB official / 52 GB Ollama | llama.cpp/ik_llama.cpp hybrid MoE build; all expert weights required | Exceeds cap |

Sources: https://docs.github.com/en/actions/reference/runners/github-hosted-runners ; https://ollama.com/library/qwen2.5-coder ; https://ollama.com/library/deepseek-coder-v2/tags ; https://ollama.com/library/gpt-oss ; https://ollama.com/library/qwen3-coder ; https://huggingface.co/tensorblock/Qwen_Qwen3-Coder-30B-A3B-Instruct-GGUF ; https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF ; https://ollama.com/library/qwen3-coder-next . See prior research docs/research_intelligence/AUTONOMOUS_CODER_MODEL_SELECTION_20261221.md for external speed evidence; not Vincent results. Kaggle, Oracle, Colab and Databricks capacities/authorization remain conditional. Never treat provider published size as measured allocated hardware. No paid capacity or unapproved provider access.

## Protocol
One explicit workflow invocation, capacity metadata first, then serialized separate standard CPU runners only for admitted digest-pinned models. Compare Aider 0.86.2 with a distinct constrained full-file JSON replacement tool, not repeat of the failed unified-diff route. Both run identical initial git trees, fixed objective, independent verifier and same 4096 context/600 output/155 sec per turn, limited two attempts. Measure per-task results, wall time, decode tok/s, prompt and generation timings, repair attempts, sampled host and Ollama RSS (RSS sum may double count shared pages); no unsupported claims about hardware or costs. Tool probe scores one native function schema and argument, executes only a deterministic local read; not sufficient for general tool reliability. Test failure feedback is constrained and verifier integrity checked. Exact commit and independent post-commit verifier on pass. Artifacts 30 days. $0 paid compute because standard hosted public CI only; not a promise of persistent free hosting. No model transcripts, credentials or production code mutation.
 
## Final selection still outstanding
1. Inspect every terminal result artifact; distinguish model/editor failure, setup/runtime failure and capacity HOLD. Require actual repeatability, test-feedback repair, scoped changes, multi-file pass and valid tool behavior.
2. Evaluate alternate compatible runtimes and quantizations only after capacity and pinned support; use same suite and compare quality, speed, memory, stability. No unapproved low-bit force-fit; if hosts cannot admit them record not evaluated, not failed. The current first wave does not establish superiority across all runtimes.
3. Nominate on evidence, not theoretical benchmarks. Run genuine existing Vincent security repair with decomposed exact symbols and additional genuine feature/multifile tasks, independent full regression suite, separately validated Git branch and draft PR only. No live write token in inference. Fixture commits are not real repository PRs. No final winner until these gates and the feasible alternatives are resolved. 
