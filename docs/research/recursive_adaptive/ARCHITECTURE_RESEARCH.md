# Recursive Reasoning & Adaptive Compute — Public Research Synthesis (2026-12-19)

Clean-room architectural principle extraction for Vincent AI (`617,426,443` parameters, 27 banks, 56 blocks). Zero external weights imported; all proprietary systems treated strictly as documented behavioral/interface concepts without claiming access to closed implementations.

## Verified Public Sources & Licensing

| Architecture / Technique | Primary Source | License / Availability | Extracted Principles Adopted in `vincent/recursive_adaptive/` |
|---|---|---|---|
| **Tiny Recursive Model (TRM)** | Jolicoeur-Martineau (2025), *Less is More: Recursive Reasoning with Tiny Networks*, `arXiv:2510.04871` | Public paper; community implementations (`lucidrains/tiny-recursive-model`) MIT | Single shared-weight recursive network refining `(y, z)` with persistent input anchor `x`, deep supervision across refinement steps, and detached carry between outer iterations |
| **Hierarchical Reasoning Model (HRM)** | Wang et al. / Sapient Intelligence (2025), *Hierarchical Reasoning Model*, `arXiv:2506.21734`; `github.com/sapientinc/HRM` | Paper CC BY 4.0; official repository **Apache-2.0** (CUDA/FlashAttn extensions excluded; CPU-native clean-room only) | Dual-timescale fast latent micro-cycles (`z_L`) + slow outer updates (`z_H`), 1-step gradient stability avoiding deep BPTT divergence |
| **Coconut (Continuous Latent Thought)** | Hao et al. / Meta FAIR (2024), *Training Large Language Models to Reason in a Continuous Latent Space*, `arXiv:2412.06769`; `github.com/facebookresearch/coconut` | Public paper & research repo; community PyTorch (`lucidrains/coconut-pytorch`) MIT | Continuous latent reasoning iterations directly over hidden states before token emission |
| **Universal Transformers** | Dehghani et al. (2018), *Universal Transformers*, `arXiv:1807.03819` | Public research paper | Shared-weight depth reuse with explicit step embeddings (`step_embed`) |
| **Adaptive Computation Time (ACT) & PonderNet** | Graves (2016) `arXiv:1603.08983`; Banino et al. (2021) `arXiv:2107.05407` | Public research papers | Learned halting head with geometric-prior KL regularization and ponder-cost penalty (`ponder_geometric_kl`) |
| **CALM (Confident Adaptive LM)** | Schuster et al. (2022), *Confident Adaptive Language Modeling*, `arXiv:2207.07061` | Public research paper | Calibrated logit-margin & entropy early-exit gating combined with latent-delta convergence to prevent false confidence |
| **DeepSeek-R1 & GRPO** | DeepSeek-AI (2025), *DeepSeek-R1*, `arXiv:2501.12948` | Open-weight / MIT code & paper | Verifiable-reward reasoning traces & structured self-verification signals (adapted cleanly to CPU supervised verified traces without expensive online RL rollouts) |
| **Qwen QwQ / Qwen3 Thinking** | Alibaba Qwen Team (2025) | Apache-2.0 open weights / public technical blog | Controllable thinking-budget toggle (`enabled=False/True`, `max_steps` budget) separating fast direct inference from deep reasoning |
| **Claude / ChatGPT / Gemini Thinking Budgets** | Public API documentation only | **Proprietary (closed weights & internals)** | Only public high-level design contracts noted: explicit reasoning budget caps, verifier-backed error continuation, and clean feature switches |

## Why Prior Naive Looping Failed on Vincent (and How This Fixes It)

Claude's `research/vincent-learning-core-20261219` (`a379b2e0`) proved that naive uniform `looped_depth_2` cost `1.9x` compute and **lost to a compute-matched 1-pass control by `-3.6pp`** (`0.343` vs `0.378`). Four root causes were addressed directly:
1. **No input anchor re-injection:** looping the full stack drifts from prompt operands. Fixed via persistent `x_anchor = h^(0)`.
2. **Quadratic attention overhead on every loop:** re-running full backbone attention doubles CPU cost for easy tokens too. Fixed via lightweight $O(T \cdot D)$ causal depthwise mixing + bottleneck SwiGLU (`<0.01%` of 617M parameters) and **per-sample adaptive early exit** (`min_steps=1`).
3. **Final-step-only loss + uncalibrated halting:** fixed via progressive **deep supervision**, **final-to-early self-distillation**, and **correctness-calibrated halting supervision** (halt target = 1 iff all supervised tokens at step $k$ are exact).
4. **Zero-init inner gradient dead zone:** fixed via **AntitheticSwiGLUBlock** (`act(u) - ref(u) == 0.0` at step 0 with immediate nonzero inner gradients).
