# ws_knowledge — neuro-symbolic reasoning tools (verifiers + engine tools)

Package: `vincent/knowledge/` · tests: `tests/test_ws_knowledge.py` (17 tests, ~1.3 s) ·
experiment: `experiments/ws_knowledge.py` → `docs/results/ws_knowledge.json` (seeds 0,1,2; ~15 s CPU).

**Honesty note.** Every dataset here is synthetic and template-generated. The numbers show that the tools work
correctly and how robust the template parsers are to paraphrase. They say nothing about general language
understanding or the ability of a large model. The NL parsers are cue/regex based, and the held-out results below
show what that costs.

## Components and math

| Module | What it does | Key math / guarantee |
|---|---|---|
| `logic.py` | Propositional parser (ASCII/unicode/keyword connectives), truth tables, NNF, distributive CNF, Tseitin, DPLL, entailment, equivalence, model enumeration, deletion-based MUS | KB ⊨ φ ⇔ KB ∧ ¬φ UNSAT. Tseitin is equisatisfiable in O(\|φ\|). DPLL (unit propagation, pure literals, MOM branching, iterative) is sound and complete. Every returned model is re-checked by evaluation. |
| `syllogism.py` | Monadic FOL (categorical A/E/I/O, sorites, named individuals) decided by SAT | Venn-region encoding: r_b = "region b non-empty" and m_{c,T} = membership. Monadic FOL has the finite-model property, so the procedure is complete. Verified: 15/256 moods valid under the Boolean reading, 24 with existential import. Returns valid / contradicted / unknown plus a countermodel. |
| `datalog.py` | Datalog with stratified negation, comparison built-ins, semi-naive forward chaining, proof trees, independent proof checker | Least fixpoint of T_P. Semi-naive only fires rules that use at least one Δ-fact. Programs with recursion through negation are rejected, and so are unsafe rules. |
| `mathsolve.py` | Whitelisted sympy parsing; equations, systems, inequalities, simplify, diff/integrate/limit, exact rationals; step and answer verification | Expression step a→b is checked as simplify(a−b)=0, with random-rational refutation first. Equation step compares solution sets and labels it lossy or spurious. Antiderivatives are checked by d/dx. `check_answer` gives an RLVR reward. |
| `units.py` | SI dimension vectors in Q⁷, unit parser (prefixes, ^, /, parentheses, juxtaposition), exact `Quantity` arithmetic, affine °C/°F conversion, formula homogeneity checker | Adding or comparing quantities needs equal dimensions. Exponents and the arguments of exp/log/sin must be dimensionless. Unit scales are exact `Fraction`s. |
| `neurosym.py` | Word problem → equations → sympy gold. Program-of-thought runs in the `run_python` sandbox. Pluggable `Generator` with `NoisyMockGenerator` and a `TinyLMGenerator` adapter. `verify_answer` abstains when it cannot parse. Generate-then-verify with a symbolic fallback. NL syllogisms → `Cat`/`Member` → SAT | The verdict comes from `math_equal` against the symbolic solution. The PoT program is a second, independent path from the parse to the answer. |
| `hypothesis.py` | Welch t (with CI and Cohen's d), χ² independence (Cramér's V), OLS with t-CIs, exact binomial Bayes factor, BIC Bayes factor for two samples, Mantel–Haenszel stratified analysis with Simpson-reversal flag, `evaluate(Hypothesis, data)` | Matches scipy to 1e-10 (tested). Simpson is flagged when sign(pooled RD) ≠ sign(log OR_MH) and every stratum agrees with OR_MH. |
| `citations.py` | Claim vs cited passage → supported / contradicted / unsupported. Citation audit (misattributed). Labelled corpus generator | Entity check, then lexical coverage with stemming and synonyms, then number/date slot consistency, then negation parity and antonym direction. |
| `consistency.py` | Statement sets → facts / order relations / rules. Detects numeric, exclusive, negation and temporal conflicts (birth/death years, cycles in "before" via DFS), plus logical conflicts by SAT with an at-most-one constraint on functional attributes and a MUS to locate the culprits | Consistent ⇔ the propositional encoding is SAT. The MUS is subset-minimal. |
| `tools.py` | `KNOWLEDGE_TOOLS` (sat, entails, solve, simplify, diff, integrate, units, dimcheck, datalog, syllogism, consistency), `run_all_tool_calls` (engine tools plus these), `verify_knowledge(kind, output, task)` → `VerifyResult` | Uses the same `<tool:NAME>arg</tool>` protocol as `engine.reasoning`. |

## Results (mean ± std over seeds 0,1,2; `docs/results/ws_knowledge.json`)

| Component | Metric | Dev templates | Held-out paraphrases | Baseline |
|---|---|---|---|---|
| DPLL (3-SAT, n=12, m=51, 60 instances per seed) | agreement with brute force | 1.000 ± 0 | n/a | brute force: 5.5 ms vs DPLL 0.21 ms per instance |
| Word-problem verifier (noisy mock, p_correct=0.6) | coverage (parsed) | 1.000 ± 0 | **0.000 ± 0** (abstains) | — |
|  | error-detection F1 (given parsed) | 1.000 ± 0 | n/a | — |
|  | final accuracy: generate→verify→symbolic fallback | **1.000 ± 0** | 0.610 ± 0.043 | raw generator 0.553 ± 0.054 (dev), 0.603 ± 0.037 (held-out) |
|  | PoT sandbox agrees with sympy (seed 0) | 1.0 | n/a | — |
| TinyLM generator (0.29M params, 250 SFT steps, "a+b" word problems) | raw acc / flag F1 / accepted precision | 0.850 ± 0 / 1.0 / 1.0 | — | — |
| NL syllogisms, dev lexicon | coverage / acc on parsed | 1.0 / 1.0 | **0.0** / n/a | — |
| NL syllogisms, extended lexicon | coverage / acc on parsed | 1.0 / 1.0 | 0.337 ± 0.062 / 1.0 | — |
| Two-sample difference (d=0.6, n=40 per group, 600 per seed) | F1 / acc | 0.826 ± 0.019 / 0.848 ± 0.014 | n/a | type-I rate 0.068 ± 0.011 (300 nulls per seed; a separate 3000-null check gave 0.048) |
| Trend (OLS, slope 0.3, n=50) | F1 | 0.899 ± 0.026 | n/a | — |
| Simpson detection (n=1500) | F1 | 0.994 ± 0.008 | n/a | — |
|  | correct causal verdict | stratified **0.983 ± 0** | n/a | naive pooled test 0.489 ± 0.008 |
| Citation support (3-class) | macro-F1 | 1.000 ± 0 | **0.949 ± 0.008** | lexical overlap 0.445 ± 0.027 (dev), 0.471 ± 0.019 (held-out) |
| Misattribution audit | F1 | 1.000 ± 0 | — | — |
| Contradiction detection (set level) | F1 | 1.000 ± 0, localisation 1.0 | **0.000** (100 % of statements unparsed) | negation-only F1 0.286 (dev), 0.032 (held-out) |

What the results mean:
* The symbolic cores (SAT, monadic logic, Datalog, sympy, units, statistics) are exact or match their references.
  Their errors come only from sampling noise in the statistical tests (power at d=0.6 and n=40 is about 0.72, as
  the recall shows).
* The verifiers **raise accuracy a lot on in-template inputs** (word problems 0.55 → 1.00; Simpson verdicts
  0.49 → 0.98) and **never give a wrong verdict when they cannot parse: they abstain**. Precision on parsed inputs is
  1.0 everywhere. The cost is coverage: held-out paraphrases drop word problems, syllogisms (dev lexicon) and
  consistency extraction to **0 % coverage**. The citation checker is the exception (0.949 macro-F1 held-out) because
  it uses content-word features rather than sentence templates. Its remaining held-out errors are direction claims
  ("saw its X rose"), where the polarity heuristic misfires (79 % accuracy on that sub-kind).
* The "extended" syllogism lexicon (cues added *after* seeing the held-out failure) recovers only 34 % coverage.
  That is the usual template treadmill, and it is reported as a negative result.
* Null / negative results: the held-out generate-verify accuracy (0.61) is not significantly different from the raw
  generator (0.60). The two-sample type-I rate of 0.068 ± 0.011 on 300 nulls per seed is within sampling noise of
  0.05 (the 3000-null check gave 0.048).

## Limitations
1. **Template-based parsing** (word problems, syllogisms, statement extraction) does not generalise to unseen
   phrasings. It abstains, which is safe, but that is not robust. The path forward is to let an LLM produce the
   formal representation (equations / `Cat` / facts in JSON) and keep the symbolic checker. The parse can then be
   cross-checked by the PoT execution path and by back-substitution.
2. Citation polarity and slot alignment are sentence-level heuristics, not NLI. Units: affine temperatures only
   convert. Fractional powers of unit scales are rounded to rationals.
3. The DPLL has no clause learning (no CDCL). It is fine up to a few hundred variables. Larger problems should use
   a CDCL solver such as pysat or minisat behind the same `dpll()` interface.
4. The noisy-mock generator has a *known* error model. The TinyLM result is evidence that the mechanics work, not a
   capability claim.

## Integration plan
* **Engine tools:** replace `run_tool_calls` with `knowledge.tools.run_all_tool_calls` (a superset), or merge
  `KNOWLEDGE_TOOLS` into `engine.reasoning.TOOLS`. Add tool descriptions to the system prompt for routes
  `math`/`logic`/`science`.
* **Engine verification:** pass `verify_fn=lambda text: verify_knowledge(kind, text, task).ok` to
  `IntelligenceEngine.solve`. An abstain (`meta.abstain`) should map to `None` (unverified), not to `False`.
* **RLVR:** `verify_knowledge` and `mathsolve.check_answer` are deterministic reward functions. Skip abstained
  samples rather than scoring them 0. The generators (`make_word_problems`, `make_syllogisms`, `make_claims`,
  `make_statement_sets`, hypothesis data) give self-labelled training and eval tasks. Held-out templates should
  stay held out.

## GPU migration (96 GB RTX PRO 6000 / Databricks, Qwen3-scale)
The symbolic tools are CPU-only and cheap (ms per call), so run them in the reward or verification worker pool next
to vLLM. They need no GPU. Steps:
1. Wrap a Qwen3 backend (`vincent.serve` transformers/vLLM backend) as a `Generator`
   (`generate(prompt)->str`) and swap it in for `NoisyMockGenerator`.
2. Use the LLM as the **semantic parser**: prompt it for JSON (equations / categorical statements / facts), validate
   the JSON against the dataclasses, and solve symbolically. Re-measure held-out coverage, which is expected to fix
   limitation 1.
3. In GRPO/RLVR (`vincent.training.algos.grpo_loss`), call `verify_knowledge` per rollout from a process pool sized
   to the CPU cores (`run_python` already sandboxes PoT).
4. Replace DPLL with CDCL (pysat) for large KBs.

No change to the dimensional, statistical or Datalog code is needed.
