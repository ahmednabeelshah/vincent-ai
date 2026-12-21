# Vincent AI evidence-driven problem registry — 2026-12-21

## Audit scope and evidence boundary

Audited the current `main` source at `09b4dd1f2e15730c36f46c00bb5d44a8cecd7c0f`, the unified 15-minute public research workflow, the public evolution runner/model, its focused tests, the public state branch, issue #17, run logs and current operating handoff. Repairs are isolated on `research/autonomous-intelligence-repair-20261221`.

This registry does not claim that every model-science question can be diagnosed from a public synthetic proxy. Statuses describe only the evidence in the inspected source and run receipts. Public synthetic results are never treated as native Vincent results.

## Confirmed findings

| ID | Severity | Problem / evidence | Root cause and affected components | Correction / status | Validation and residual risk |
|---|---|---|---|---|---|
| PERSIST-001 | High | Run [50714713222](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50714713222) completed experiment 2,047 and then failed with HTTP 502 in `Store.save()`. The state branch and issue #17 both contain experiment 2,047, but the state had `finished=false`. | A Contents API PUT can commit even when the client receives an ambiguous 5xx/timeout. The runner had one direct PUT and treated the exception as terminal, without reconciling remote state. Affected: `scripts/vincent_evolution_runner.py`, state branch. | Added bounded transient GET retries, content-addressed branch reconciliation, immutable-commit byte verification and conditional retry only when the branch remains at the exact previously loaded blob. Unexpected concurrent state fails closed. **Implementation complete; CI validation pending.** | Focused tests cover committed-after-502, not-committed-after-502, unexpected branch movement and transient immutable-readback failure. No public research run is required to validate this persistence repair. Residual risk: provider-wide or prolonged API outages still stop the cycle safely. |
| DOC-001 | Medium | `docs/research_intelligence/PUBLIC_EVOLUTION.md` described a six-minute campaign, 12 trials/cycle, a 45-minute daily experiment cap and 64 trials/day. `CONTINUOUS_RESEARCH.md` described a three-submission/day cap. These conflict with the newer owner directives in `AGENTS.md`. | Historical operating parameters remained in active-facing documents after policy changes. Affected: research documentation and downstream agent handoffs. | Add dated current-status sections that explicitly supersede the stale caps while preserving historical context. **Implementation pending.** | Review document diffs and ensure no production, native, or scheduler policy is activated by these documentation changes. |
| BENCH-001 | High | Public evolution evaluates six generated algorithmic domains (addition, comparison, toy-PnL, multi-step arithmetic, retrieval equality and parity logic). It uses disjoint numeric operand intervals and paired counterfactuals. Run 232 reports near-ceiling synthetic test accuracy (0.99988 for the final recorded candidate panel). | The benchmark measures a narrow synthetic task generator; disjoint operand ranges do not create unfamiliar task structures, natural-language reasoning, real code, or open-world knowledge. A rising score here is not broad intelligence evidence. | Record as an explicit scope limitation; do not present proxy saturation as model intelligence. A separately reviewed, rights-admitted benchmark suite is still needed. **Open.** | No native/general-reasoning gain can be inferred. A robust replacement benchmark requires licensing, contamination review, sealed final sets and a separately controlled evaluation design. |
| TRANSFER-001 | High | Proxy network has 41,473 parameters; the native architecture is 617,426,443 parameters. Latest documented native result is 39/64 exact and 8/32 both-correct pairs; no native checkpoint is promoted. | Public proxy optimization and native weights/checkpoint custody are separate systems. No intermediate-scale, actual-weight transfer result was available in the public artifacts inspected. | Keep proxy/native evidence separate. Native validation remains gated by protected exact-source review, authorized private execution, private checkpoint custody and a free admitted execution lease. **Externally blocked.** | Public workflows must not access private weights, credentials or corpus; no native submission or promotion is authorized by this repair. |
| EVAL-001 | Medium | Each trial uses a distinct deterministic seed, train/dev/test/retention panels with disjoint underlying operand intervals, and `alpha = 0.05 / (n * (n + 1))` sequential spending. The current test does not establish generalization to structurally unfamiliar tasks. | The experiment framework has useful anti-reuse/statistical controls, but it lacks a sealed campaign-level final evaluation outside the repeatedly consulted promotion pipeline and multi-seed replication of exact configurations. | Preserve current paired-control, retention and sequential-alpha gates. Add preregistered multi-seed replications and a frozen external final suite in a future reviewed phase. **Partially corrected / remaining gap open.** | The alpha-spending series sums to 0.05 over trial indices. This is not proof that every modeling assumption or dataset generator is valid; statistical validity still depends on the paired outcomes and selection protocol. |

## Suspected findings requiring targeted diagnostics

| ID | Severity | Suspicion and evidence gap | Diagnostic needed | Status |
|---|---|---|---|---|
| OPT-001 | Medium | Gradient pathologies, dead units, optimizer degradation and learning-rate instability cannot be assessed from the stored aggregate accuracy/paired outcomes; no per-layer gradient/activation health history was found in the reviewed runner receipts. | Add low-overhead finite-value, gradient-norm, activation-sparsity and optimizer-moment diagnostics to a separately reviewed experiment; compare across seeds and compute-matched controls before changing optimization. | Suspected |
| RESEARCH-001 | Medium | Selection repeatedly uses accumulated development outcomes. Experiment sequence IDs and exact seeds provide replay identity, but no canonical mechanism/configuration fingerprint registry was found in the current runner. Repeated configurations may represent useful replication or wasteful duplication; the distinction is not recorded explicitly. | Recover all historical rows from the state branch's immutable commit history; fingerprint operator, parent champion, spec, data-generator version and seed policy; distinguish preregistered replication from accidental duplicate work. | Suspected |
| DISPATCH-001 | Medium | Workflow dispatch run 230 and run 232 show the `contracts` job skipped because it runs only on `push`. This may be intentional separation of test and research cadence, but means a manual main-branch dispatch does not itself prove that tests passed for that exact SHA. | Check required branch protections/status policy and exact-SHA contract receipts before any future main dispatch; do not infer test success from the research job succeeding. | Suspected |

## Verified safeguards already present

- The public state write uses the GitHub Contents API optimistic `sha` and verifies content at an immutable commit after a normal successful response.
- Model checkpoint packing includes weights, Adam first/second moments, step count and SHA-256 integrity; unpacking rejects mismatched keys, shapes, dtypes, non-finite values and metadata.
- Focused tests check exact model/optimizer checkpoint round-trip and deterministic continuation.
- Train/dev/test/retention generation uses separate operand intervals and per-trial deterministic seeds; the focused test asserts no exact training/test positive-pair overlap for its fixture seed.
- Candidate admission uses matched continuation controls, a paired exact sign test, sequential alpha spending, retention checks and accuracy safety checks.
- Workflow concurrency is non-cancelling and keyed by Git ref; the research cycle is guarded to run only on `main`.
- Public workflow code identifies itself as `PUBLIC_SYNTHETIC_ONLY`; native feedback sync does not authorize private submission.

These safeguards reduce specific risks; they do not establish absence of all leakage, shortcut learning, catastrophic forgetting, representation collapse, expert-routing issues, or native transfer failure.

## Explicitly not established by this audit

No inspected evidence establishes or disproves broad language reasoning, code synthesis/debugging, long-horizon planning, causal discovery, hallucination rates, calibrated uncertainty, catastrophic forgetting on real tasks, expert load balance, attention bottlenecks, native neural-bank cooperation, or general OOD transfer. No GPU, paid compute, private weights, native submission, Vercel deployment, production change, or main-branch change was used for this audit.

## Next research order

1. Validate PERSIST-001 with isolated contract CI; keep the cycle job main-only.
2. Finish historical experiment-row recovery and reproducible summary generation from immutable state commits.
3. Design a licensed, contamination-reviewed, structurally unfamiliar benchmark with train/dev/retention and a one-use sealed final set.
4. Add compute-matched, multi-seed ablations and instrumentation before changing optimizer or architecture mechanisms.
5. Diagnose proxy-to-native transfer only after separate private custody, source review, authorization and execution gates all pass.
