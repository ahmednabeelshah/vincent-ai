# Vincent: final research-lab report and roadmap

Status: 2026-12-07. Integration branch `claude/admiring-hypatia-iloc4j`. Nothing merged to `main`. No paid API, GPU, AWS or frontend changes.

## 0. How to read this report
Every number in `docs/results/*.json` comes from **CPU experiments on tiny models (~0.3M parameters), simulated solvers or fixtures**. They test whether mechanisms work and whether code is correct. **None is evidence of improved intelligence in Qwen3-32B or any large model.** No public benchmark (GSM8K, MMLU-Pro, ...) was run on real data; `ws_bench` results are fixture smoke tests. GPU figures are analytic estimates, never measured. Citations and licence terms in `ws_review*` are recalled from memory and unverified (web unreachable).

## 1. What exists (all merged, tested; full regression recorded in HANDOFF.md)
| Area | Module(s) | Evidence level |
|---|---|---|
| Verifiers, eval lab, data factory, engine, training framework, serving, licence gate, notebooks | `vincent/{verifiers,evalab,datafactory,engine,training,serve,licensing}` | tests + tiny-model experiments (RESULTS.md) |
| Architectures | `research/arch` | 3 seeds, tiny |
| Collaborative learning | `research/collab` | 3 seeds, tiny |
| Reasoning search | `reasoning` | simulated generator |
| Training-algorithm lab | `training/algolab` | 3 seeds, tiny |
| Compounding loop, results DB | `improve` | tiny; negative |
| Merging lab | `training/merge_lab` | 3 seeds, tiny |
| Architecture/HPO search | `research/autoarch` | synthetic fns + tiny |
| Data infrastructure | `datafactory/{scale,generators}` | throughput on shared CPU |
| Benchmark adapters (15) | `benchmarks` | fixtures only |
| Memory | `memory` | synthetic world |
| Routing + held-out set | `routing`, `data/routing` | 405 author-written prompts |
| GPU estimates/configs | `training/gpu`, `configs/gpu` | estimates; params exact vs meta-device HF |
| Inference infra | `serve/infra` | CPU mechanics |
| Knowledge/symbolic | `knowledge` | synthetic labelled sets |
| Agents | `agents` | mock policies |
| Security + stress | `security`, `tests/stress` | adversarial tests |
| Math audit | tests + 6 fixes | gradchecks, simulations |
| Research review | `docs/research/ws_review*.md` | unverified citations |

## 2. Measured findings that should drive decisions (tiny/simulated; direction only)
**Worked**
- Rejection-sampling SFT (0.23 to 0.875) and verified-reward GRPO on an easy distribution (0.087 to 0.443) both learned; GRPO gained almost nothing when the base was already strong (RESULTS.md E7, E8).
- Verifier hardening: legacy code verifier accepted 8/10 reward hacks and 10/12 sandbox side-effects; hardened accepted 0/10 and 3/12 (`ws_security`).
- Real bugs found by audit and stress work: fp16 GradScaler crash on first overflow, early-stop weight restore, NaN trials promoted by HPO, generate overflow, LoRA memory double count, data-pipeline checkpoint not crash-consistent (`ws_mathaudit`, `ws_security`).
- Infrastructure mechanics: KV cache exact and faster; paged KV utilisation 0.90 vs 0.31; prefix-cache hit rate 0.86; speculative decoding exact at T=0 and distribution-preserving (chi2 p=0.40); canary rollback caught injected faults in 3/3 seeds (`ws_infer`).
- GP Bayesian optimisation beat random search on Branin/Hartmann-3 (regret 0.027 vs 1.63; 0.015 vs 0.35) (`ws_autoarch`).
- Logistic regression router 0.866 on a held-out, non-template-overlapping set; regex baseline 0.403 (`ws_routing`).

**Did not work / null (do not carry forward without new evidence)**
- Collaborative learning: DML, ONE, KDCL, bidirectional KD, FedAvg trunk, PCGrad, gradient consensus all null or worse than equal-compute independent baselines; online specialist KD significantly worse (`ws_collab`). Cross-verified correction was only suggestive (+0.036, p=0.07).
- Preference methods (DPO/IPO/KTO/SimPO) at or below SFT; RL arms did not beat base at the tiny budget (`ws_algolab`).
- Architecture variants (MoE, hybrid, MoD, looped, latent) not shown to beat dense; p-values would not survive correction (`ws_arch`).
- Cross-task merging stays near chance; Fisher/RegMean/searched coefficients no better than uniform task arithmetic (`ws_merge`).
- Compounding loop: the clean targeted candidate was rejected 12/12 (forgetting); the apparent gain came from a mislabelled sabotage candidate passing the gate; the gate does not catch symmetric label noise (`ws_improve`).
- Search: trained PRM near chance (AUC 0.40-0.54); with a goal test best-of-N matches/beats tree search at equal compute (`ws_reasoning`).
- Memory graph adds explanations, not accuracy, over the conflict-resolving store (`ws_memory_extra`).
- Decontamination recall 0% on word-substitution paraphrases (`ws_data`); synthetic diversity low for logic/tool-use templates.
- Agent results saturate (mock policies, oracle contracts) and the policy ranking flips with the noise assumption (`ws_agents`).

## 3. Open defects and risks
1. `vincent/serve/auth._fails` throttle table grows without bound (reported by ws_security; not fixed).
2. Code sandbox still has no filesystem namespace (3/12 side-effect attacks succeed); run only in disposable containers.
3. MoE aux loss averages over padding positions (documented by math audit; not fixed).
4. Regression gate false-positive rate 1-5.8% per domain without multiplicity correction.
5. `docs/GPU_ESTIMATES.md` predates the LoRA double-count fix (~2 GB pessimistic); prefer `docs/research/ws_gpu.md`.
6. Training-data poisoning experiment not run; `ws_improve` autonomous-experiment runner (Part B) never recovered.
7. Licences: `verified_on` is null for every non-test model. The gate stays closed until a human fills it in.
8. All citation ids and licence clauses in `ws_review*` are unverified.

## 4. Prioritised roadmap (ordered by measured evidence plus ws_review; all steps need explicit human authorisation for GPU/paid use)
0. **Human gate (no compute):** verify licences, fill `verified_on`; check citations; fix items 1 and 3 in section 3.
1. **Day-1 GPU calibration** (about 6 GPU h): measure MFU and memory against `ws_gpu` estimates; Qwen3-0.6B smoke run of the SFT, eval, merge and serve loop (`configs/smoke_qwen3_0p6b.yaml`).
2. **Real baseline:** stage public benchmark files, run `vincent/benchmarks` on base Qwen3-32B via vLLM with CIs (the only way to make any intelligence claim).
3. **Stronger decontamination** (n-gram plus fuzzy/embedding) before any score is published.
4. **SFT with QLoRA on verified, decontaminated data** (rejection sampling first; the largest tiny-model gain), gated by the regression gate.
5. **RLVR/GRPO** only on prompts with 10-80% pass rate; monitor frac_pos and KL.
6. **Adaptive test-time compute** (engine effort tiers; best-of-N/self-consistency, not tree search or learned PRMs, until PRMs beat random on real data).
7. **Serving:** vLLM/SGLang with prefix caching and the canary/rollback controller.
8. **Demote:** DPO (ablation only), DML/KD variants, merging of cross-task specialists, exotic architectures, PRM-guided search, until a real-scale ablation shows benefit.
9. Re-run the compounding loop at scale with the promotion-precondition fixes (mandatory verifier, replay, 5+ seeds).

## 5. Reproduce
`/opt/vvenv/bin/python -m pytest tests -q`; each experiment: `nice -n 10 /opt/vvenv/bin/python experiments/ws_<name>.py`; results DB: `python -m vincent.improve.resultsdb import --db runs/results.db`.
