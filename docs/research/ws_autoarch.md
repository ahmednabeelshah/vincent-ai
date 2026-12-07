# ws_autoarch: automated architecture / HPO search on a tiny TinyLM task

Code: `vincent/research/autoarch/{bo,pareto,arch}.py`; tests `tests/test_ws_autoarch.py`; experiment `experiments/ws_autoarch.py`
-> `docs/results/ws_autoarch.json` (+ resumable evaluation cache `ws_autoarch_evals.jsonl`, 171 unique trainings). 181 CPU-s total, 1 thread.

## Method
**Space.** d{16,32,48,64}, layers{1,2,3}, heads{1,2,4}, ff{32,64,128}, n_experts{0,2,4}, top_k{1,2} mapped from the unit cube by
binning (dense models canonicalise top_k=1 so cache keys dedupe). **Objective.** Train TinyLM on `tasks.make("+")` (2-digit addition)
for 99 AdamW steps (lr 3e-3, batch 32, fixed per-config seed => deterministic), score = teacher-forced completion-token accuracy on 200
held-out examples. Training FLOPs ~ 6 * active_params * tokens (MoE experts scaled by top_k/n_experts).

**GP + EI.** y standardised, f ~ GP(0,k), Matern-5/2 k(r) = (1 + sqrt5 r + 5r^2/3) exp(-sqrt5 r), r = |x-x'|/ell. K = k(X,X) + s_n^2 I = LL^T,
alpha = K^-1 y, posterior mu* = k*^T alpha, var* = k(x*,x*) - |L^-1 k*|^2. (ell, s_n) chosen by max log marginal likelihood
-1/2 y^T alpha - sum log L_ii over a 4x4 grid. Minimisation EI with incumbent y+: z = (y+ - mu)/sigma, EI = (y+ - mu) Phi(z) + sigma phi(z);
maximised over 1500 random + local candidates. **Aging evolution** (Real et al. 2019): population 8, tournament 3, one-coordinate Gaussian
mutation, discard oldest. **Successive halving**: existing `vincent/training/hpo.py`, 24 configs, budgets 33 -> 99 steps, eta 3; costs 16 full-eval equivalents,
equal to the 16-evaluation budget of the others (curve counted only from 99-step results). **PBT**: pop 4, 4 rounds x 30 steps, bottom quartile copies weights from a top-quartile member
then perturbs lr, wd by x{0.8,1.25}; control = identical compute, no exploit. **Pareto**: Deb non-dominated sorting; exact hypervolume by slicing; objectives
(-acc, log10 params, log10 FLOPs), reference (0, max+0.05, max+0.05). **Compute-aware pick**: argmax acc - 0.05 log10(FLOPs/min).

## Results (seeds 0,1,2 for search; 6 seeds for synthetic)
Synthetic functions, 40 evals, final regret mean +- std (6 seeds):

| algo | Branin | Hartmann-3 |
|---|---|---|
| random | 1.63 +- 0.86 | 0.346 +- 0.216 |
| aging evo | 0.68 +- 0.57 | 0.356 +- 0.361 |
| BO Matern EI | **0.027 +- 0.028** | **0.015 +- 0.029** |
| BO RBF EI | 0.164 +- 0.130 | 0.035 +- 0.035 |

GP-BO clearly dominates on smooth low-dimensional functions; aging evolution beats random on Branin but is not distinguishable from random on Hartmann-3.

TinyLM architecture search, 16-evaluation budget, 3 seeds, best token accuracy (mean +- std):

| algo | best acc | 3D-front hypervolume |
|---|---|---|
| random | 0.653 +- 0.009 | 1.22 +- 0.25 |
| aging evo | 0.651 +- 0.009 | 1.00 +- 0.42 |
| BO EI | 0.655 +- 0.010 | 0.99 +- 0.42 |
| successive halving | 0.642 +- 0.025 | 0.26 +- 0.06 (only ~8 full-budget configs) |

**All differences are within noise (not significant)**. The landscape on this proxy is flat near the top (many configs at 0.64-0.66),
three seeds cannot separate methods, and 16 evals is below BO's regime. Per-algorithm best-so-far curves are in the JSON. Note random has the
highest hypervolume: HV rewards diversity (small and large models), which exploitation-focused searchers sacrifice. SH's HV is low simply because it
fully trains few configs, and it cannot be ahead on best-so-far curves until its first 99-step results exist (cost ~8).
Pareto front over all 84 unique 99-step configs has 13 points; the best-accuracy front end (0.660) is reached by a 78k dense and an 83k MoE model;
a 33k-param 3-layer dense model gets 0.638 at ~40% of the params. Compute-aware selection (lam=0.05/decade) picks d32/L2/ff128/4-expert top-2 (0.660, 1.1e10 FLOPs).

Proxy rank correlation (8 random configs vs 300-step accuracy; n is tiny): Spearman 0.62 for the 33-step proxy, 0.55 for the 99-step proxy -- moderate,
and not distinguishable from each other at n=8 (a 95% interval spans roughly -0.2 to 0.9).

PBT (fixed d32/L2 model, 3 seeds): 0.618 +- 0.032 vs independent 0.610 +- 0.032 -- not significant.

## Limitations
Tiny proxy task and 99-step training; accuracy saturates at ~0.66 token accuracy, so the objective has little signal range and training noise (init/data seed) is of similar size to config effects --
the cache fixes one seed per config so repeated queries hide that noise. Only 3 search seeds and 16 evaluations; the arch-search ranking is mechanics evidence only.
Parameter counts and FLOPs are analytic estimates, not measured. Hypervolume depends on the chosen reference point. SH and the others share one evaluation cache, so
configs already trained by earlier seeds are free in wall-clock but are still charged in cost.

## GPU migration
Same code with `evaluate` swapped for a Trainer run on Qwen3-style configs: search on 0.6B/1.7B proxies (width/depth/experts scaled from the target), 1-2B tokens per candidate
via the existing JSONL cache (resumable across preemptions), score = held-out loss or verifier accuracy rather than token accuracy. Use multi-fidelity (SH or BO with the cheap proxy
as a fidelity input) since each 1.7B trial costs GPU-hours; batch parallel candidates over the 96 GB card (one trial per device slice). Re-measure proxy-vs-final rank correlation on
that scale before trusting short-run proxies, and extrapolate the final Pareto choice with scaling-law fits rather than directly promoting proxy winners.
