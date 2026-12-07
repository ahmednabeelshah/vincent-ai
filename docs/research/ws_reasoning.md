# ws_reasoning: step-level search over a step generator (simulated policy)

Code: `vincent/reasoning/` (`core.py` interfaces + budget, `search.py` algorithms, `countdown.py` / `arith.py` testbeds,
`reward.py` PRM/ORM). Experiment: `experiments/ws_reasoning.py` -> `docs/results/ws_reasoning.json` (3 seeds, 40 test
problems/setting, ~6 CPU-min). Tests: `tests/test_ws_reasoning.py` (7, ~5 s).

## Interfaces
`StepGenerator.propose(problem, steps, k, rng) -> [Proposal(text, logprob)]`; `Domain` (terminal/answer/render/key);
`ValueFn(problem, [steps]) -> [0,1]` (PRM, ORM, random control); `Verifier.check_step/check_final`. Compute = number of
step generations (`Budget.gens`), identical accounting for every method; value/verifier calls counted separately.

## Algorithms
best-of-N, self-consistency (+ uncertainty-aware stop), beam, ToT-BFS (dedupe by state, threshold pruning), ToT-DFS
(best-child-first, backtrack), Graph of Thoughts (Generate / Aggregate = merge same-state thoughts and pool evidence /
Refine = resample low-value thoughts from parent), MCTS (UCT, PUCT), verifier-guided backtracking, per-step
uncertainty-aware widening, adaptive depth (escalation ladder, stop at confidence tau), decomposition (per-subgoal vote).

## Math
UCT: `a* = argmax_a Q(s,a) + c sqrt(ln N(s) / N(s,a))` (unvisited first), regret `O(sqrt(K n ln n))` per node under
stationarity. PUCT: `a* = argmax Q(s,a) + c P(s,a) sqrt(N(s)) / (1+N(s,a))`, with `P` = empirical proposal frequency
(generator prior). Backup `N+=1, W+=v`, `Q=W/N`; verifier-rejected subtrees are marked dead and propagated.

Uncertainty stopping: after m samples with top answer count k, posterior of its frequency is Beta(k+1, m-k+1); stop when
`P(theta > 1/2) >= tau`.

PRM (Math-Shepherd): for prefix `s_<=t` draw M policy completions, soft label `y_t = (1/M) sum_j 1[correct_j]` (MC
estimate of `V^pi(s_<=t)`); ORM label `1[final correct]`. Objective (soft BCE):
`L = -sum_i w_i [y_i log s(f(x_i)) + (1-y_i) log(1-s(f(x_i)))] + lambda ||theta||^2`, with class-balancing weights `w_i`.
Model: hashed n-gram / number-pair embedding bag -> ReLU MLP (CPU only). Trajectory aggregation: last / min / prod.

## Results (accuracy, mean over 3 seeds; budget = step generations; full table with std in the JSON)
Countdown/24, policy skill 1.5, slip 0.1, exact goal test available (budgets 12/24/48/96):
best-of-N .36/.45/.70/.86; ToT-DFS+PRM .34/.48/.69/.83; MCTS-UCT+PRM .12/.42/.56/.56; beam .13/.45/.45/.45;
GoT .06/.41/.47/.47; backtracking+PRM .03-.08. Same, step verifier only (no goal test): ToT-DFS+PRM .36/.53/.70/.80 ~
best-of-N+ORM .36/.45/.69/.78; self-consistency .15-.33 (voting is the wrong tool when the answer is fixed at the target);
random-value controls collapse (beam .07, MCTS .12) so *guidance matters when selection is needed*.
Arithmetic (5-op expressions, no final verifier): self-consistency .28/.36/.49/.59, uncertainty-stepwise .10/.53/.55/.62 (best
with step verifier-free), decompose .43; with a calculator step check beam/ToT/MCTS/GoT all ~.64-.70 (saturate, a
random value is equally good, so the *verifier*, not the learned value, does the work).

### Honest findings and nulls
* **The learned PRM is near chance**: AUC vs exact oracle step labels 0.40-0.54 (std ~0.05) on held-out problems;
  hashed features trained on 120 problems do not generalise. Consequently PRM-guided search is mostly **not
  significantly better than the random-value control** (countdown goal-test: within noise for DFS/MCTS), and
  PRM-thresholded backtracking is worse than random (it prunes good paths). ORM best-of-N is worse than plain
  voting and degrades with N on arithmetic (selection by a bad scorer; more samples = more chances to pick a wrong one).
* With a goal test, plain **best-of-N is the strongest or tied method at matched compute**; tree methods do not beat it
  at 96 generations. Beam/BFS/GoT plateau early because the frontier empties and leftover budget is unused (a
  limitation of these implementations, no restarts).
* Search mechanics work (budget respected, verifier pruning large gain, early stop cuts samples, decomposition) but
  these are properties of the simulator (systematic hash-seeded errors + slips), not evidence about LLM reasoning gains.

## Limitations
Simulated generator; 40 test problems/setting (differences < ~0.07 are within noise); TinyLM scratchpad policy
(`TinyLMCountdownPolicy`) is implemented but was not run in the experiment to save CPU; PRM label cost (2.8k-6.7k
generations/seed) is not charged against search budgets.

## GPU migration
Replace `SimCountdownPolicy` by a `StepGenerator` calling a vLLM-served Qwen3 (e.g. Qwen3-32B/8B, OpenAI-compatible
`n=k`, `logprobs=true`, `stop=["\n"]` as the step delimiter), batching all frontier prefixes of a level in one request
(prefix caching on). Train the PRM as a Qwen3 value head / LoRA classifier on Math-Shepherd labels from the same server
(M=8 rollouts). Cost: one step generation ~ 50-100 tokens; at ~2-3k tok/s per 96 GB RTX PRO 6000 for a 32B 4-bit model
batched, 10k problems x 96 generations x 80 tokens ~ 77M tokens ~ 7-10 GPU-hours; PRM labelling with M=8 multiplies
by ~8. Evaluate on real tasks (GSM8K/MATH) only after running them; none were run here.
