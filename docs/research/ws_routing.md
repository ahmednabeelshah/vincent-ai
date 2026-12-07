# ws_routing — held-out routing benchmark and router comparison

**Bottom line.** The earlier "100% router accuracy" came from synthetic test prompts that share templates with
training (87.5% of those test prompts are near-duplicates of a training prompt). On a new, hand-written,
cluster-split routing set (405 prompts, 8 classes, 18% non-English) the production regex `classify_intent` gets
**40.3%** (95% CI 31.9–48.7). A char n-gram TF-IDF logistic regression gets **86.6%** (CI 80.7–91.6). The existing
`NeuralRouter` gets 77.0 ± 0.8%. Using the router's probabilities in a simulated cost-aware model pool cuts regret
against the oracle from 0.140 (regex) to 0.019–0.025 utility units. **All of this is small-n, author-written data and a
simulated model pool:** it shows how the pieces work, not how they will perform in production.

Code: `vincent/routing/` (`dataset.py`, `routers.py`, `metrics.py`, `costaware.py`, `bandit.py`). Experiment:
`experiments/ws_routing.py` → `docs/results/ws_routing.json` (about 2 CPU-min, single thread). Tests: `tests/test_ws_routing.py`.
Data: `data/routing/routing_eval_v1.jsonl`, built from the hand-written sources `data/routing/src/batch_[a-f].txt`.
Shared files were not edited: `orchestrator.classify_intent` and `vincent.engine.router.NeuralRouter` are imported and wrapped.

## 1. Dataset card — `routing_eval_v1`

| | |
|---|---|
| Size | 405 prompts. Train 226 / dev 60 / test 119 |
| Classes | coding 52, pro_code 42, reasoning 58, summarization 43, fast_chat 50, general 69, creative 48, multilingual 43 |
| Languages | en 333; es 11, ur 10 (+5 Roman-Urdu), fr 10, zh 9, ar 9, de 5, it 3, pt 3, ja 3, hi 2, ru 1, tr 1 (17.8% non-English) |
| Difficulty | easy 118 / medium 204 / hard 83 (how hard it is to *route*, not to answer) |
| Ambiguous | 17 items marked `ambiguous=true` with an `alt_label` |
| Author | Written by hand by one author (the agent), in 6 writing batches of 7 topic clusters each (42 clusters, about 10 prompts per cluster, every class in every cluster) |
| Fields | id, split, batch, cluster, label, alt_label, ambiguous, difficulty, lang, text |

**Writing protocol.** Each topic cluster (cooking, astronomy, legal, crypto, …) holds one or more prompts per class,
so topic and intent vary independently: a router cannot learn "astronomy ⇒ general". Styles vary on purpose: terse
lowercase chat, typos, emoji, pasted code blocks, pasted passages to summarise, formal requests, long multi-constraint
asks, Roman Urdu, and non-English prompts whose intent is *not* translation (Urdu/Chinese/Arabic general questions,
French/Urdu poems).

**Labeling guidelines** (precedence top to bottom when several apply):
1. `multilingual`: the core task is cross-language — translation, localisation, "how do you say", grammar
   correction of a foreign-language text. A non-English prompt with another intent gets that intent (e.g. a Chinese
   question about tidal locking is `general`; an Urdu wedding poem is `creative`). Language is recorded separately in `lang`.
2. `summarization`: condense or extract key points from text that is supplied (or clearly referenced).
3. `creative`: the output is mainly artistic or entertaining — poems, stories, lyrics, names, captions, toasts, roleplay.
4. `pro_code`: system or architecture design, or multi-component production systems ("design the backend…",
   "complete SaaS with tests and deployment"). Bounded single-function or debugging tasks are `coding`.
5. `coding`: a concrete programming artefact or debugging question (function, query, regex, error).
6. `reasoning`: needs a multi-step calculation, a proof, a puzzle, or a quantitative decision analysis with a checkable result.
7. `fast_chat`: greetings, small talk, reactions, one-line chit-chat with no real information need.
8. `general`: explanations, factual or how-things-work questions, advice.

An item is marked ambiguous when two guidelines plausibly apply (e.g. "complete loyalty system … whole codebase"
is pro_code vs coding; "rent or buy?" is reasoning vs general; "explain impressionism as Monet's angry letter" is
creative vs general).

**Split policy (anti-template-leak).** Within each writing batch the clusters are shuffled with a fixed seed
(`SPLIT_SEED=2026`). 2 clusters go to test, 1 to dev and the rest to train. Test therefore shares no topic cluster with
train, and every batch feeds every split. Every class appears in every split.

**Leakage audit** (`dataset.overlap_report`, test vs train):

| comparison | word-3gram seen in train | mean max char-5 Jaccard | max | near-dup (>0.5) |
|---|---|---|---|---|
| this set, cluster split | 2.9% | 0.060 | 0.32 | **0%** |
| this set, random split | 4.5% | 0.073 | 0.48 | 0% |
| prior synthetic router data (`build_suite` seed 11 vs 13) | **93.2%** | 0.789 | 1.00 | **87.5%** |

## 2. Routers and the maths behind them

* **Regex** — `orchestrator.classify_intent` (weighted keyword signals, length fallback to fast_chat/general). It
  outputs one-hot. `RegexRouter.margin` gives the top-minus-second signal score, used as a free confidence in the cascade.
* **NeuralRouter** — the existing hash-embedding (word uni/bi-grams + char 3-grams, 1024-d) one-hidden-layer MLP, trained with Adam.
* **LogReg** — multinomial logistic regression on TF-IDF of word-bounded char 2–4-grams plus words.
  tfidf = (1+log tf)·(1+log((1+N)/(1+df))), L2-normalised. Objective: −(1/n)Σ log softmax(Wx+b)_y + ‖W‖²/(2Cn),
  C=10, solved by L-BFGS. The objective is convex, so the result does not depend on a seed. Char n-grams carry over
  to Arabic-script and CJK text.
* **kNN** — cosine on the same TF-IDF, k=7, p(c|x) ∝ ε + Σ_{j∈N_k, y_j=c} exp(cos/τ), τ=0.1.
* **Byte transformer** — 2-layer, d=64, 4-head pre-norm bidirectional encoder over UTF-8 bytes (≤160), mean-pooled,
  trained with AdamW for 20 epochs. A new encoder was needed because the TinyLM tokenizer is ASCII-only and silently
  drops Urdu, Arabic and CJK characters.
* **Ensemble** — linear opinion pool Σ w_m p_m (equal weights): (a) LR+kNN+NR+transformer, (b) LR+transformer.
* **Calibration** — temperature scaling on dev, T* = argmin_T NLL(softmax(log p / T)). ECE uses 10 equal-width bins.
* **Abstention** — selective classification: answer only if max p ≥ τ. Reported as a risk–coverage curve and AURC
  (area under the risk–coverage curve; lower is better).
* **Cascade (multi-stage)** — regex if margin ≥ 4 → LR if max p ≥ τ → ensemble. Each query pays the latency of every stage it passes through.

### Cost-aware routing (simulated pool, `costaware.py`)
Success probability s(m,c,d) = clip(S[m,c] − δ_d(1−ρ_m)), with δ = {easy 0, medium .08, hard .20} and robustness ρ_m.
Utility U = s − λ·cost − μ·latency with λ=10 per $ and μ=0.01 per s. The router does not know the difficulty d. It
maximises EU(m|x) = Σ_c p(c|x)·s̄(m,c) − λc_m − μℓ_m, where s̄ marginalises d over the train difficulty prior.
The oracle picks argmax_m U given the true (c, d). Regret = U_oracle − U_policy.

| model | $ / req | latency s | ρ | coding | pro_code | reasoning | summ | fast_chat | general | creative | multiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flash-8b | 0.0002 | 0.5 | .2 | .55 | .20 | .35 | .80 | .95 | .70 | .70 | .55 |
| coder-32b | 0.002 | 2.0 | .5 | .90 | .55 | .55 | .70 | .80 | .60 | .50 | .40 |
| coder-pro-480b | 0.015 | 9.0 | .85 | .95 | .90 | .75 | .80 | .85 | .75 | .65 | .55 |
| reasoner-r1 | 0.010 | 14.0 | .85 | .80 | .65 | .95 | .75 | .70 | .80 | .55 | .55 |
| general-70b | 0.003 | 2.5 | .6 | .70 | .45 | .65 | .88 | .92 | .88 | .85 | .70 |
| poly-mt-12b | 0.0015 | 1.5 | .4 | .45 | .20 | .40 | .80 | .90 | .70 | .75 | .95 |

These numbers are assumptions chosen to make specialisation matter. They are not measurements of real models.

**Escalation**: if max p < τ, send the query to the fallback `general-70b`. **Dynamic expert selection**: choose a set
E with |E| ≤ 2, queried in parallel with a perfect selector. s(E) = s_max + γ(1 − Π(1−s_m) − s_max), with γ=0.3 for
correlated failures. Cost is summed and latency is the maximum. Set regret is measured against the set-level oracle.

### Contextual bandit and off-policy learning (`bandit.py`)
Arms = the 6 models. Context φ(x) = calibrated LR class probabilities plus a bias term. On the train/dev pool these
are *out-of-fold* (5 cluster-grouped folds), so training contexts are not over-confident. Realised reward = Bernoulli(s) − penalty.
* LinUCB: a = argmax θ_aᵀφ + α√(φᵀA_a⁻¹φ), α=0.5, A_a⁻¹ kept up to date with Sherman–Morrison.
  LinTS: θ̃_a ~ N(θ_a, v²A_a⁻¹), v=0.3. ε-greedy ridge (ε=0.1) as a baseline. 2000 online rounds; the greedy
  policy is evaluated on test every 100 rounds (learning curve).
* Offline: 2000 events logged by an ε=0.3 uniform-exploration wrapper around the regex router. Propensity p = 1−ε+ε/6
  for the regex choice, else ε/6. Policy value is estimated with IPS, SNIPS, DM and DR. Policies are learned with the
  direct method (per-arm ridge), IPS-weighted ridge, and ridge on DR pseudo-rewards
  Γ_{i,a} = r̂(x_i,a) + 1[a=a_i](r_i − r̂(x_i,a_i))/p_i.
* Self-improvement from label feedback: `NeuralRouter.update` (the existing online step), starting from 40 examples
  and then streaming the remaining 246 train/dev examples.

## 3. Results (test split, n=119; regex/LR/kNN are deterministic, others 3 seeds as mean ± std; CI = bootstrap 95% on seed 0)

| router | acc | macro-F1 | ECE (after T) | acc 6-class orch. | acc non-English (n=23) | latency median µs | throughput/s |
|---|---|---|---|---|---|---|---|
| regex `classify_intent` | 0.403 [0.319, 0.487] | 0.386 | 0.597 | 0.403 | 0.130 | 85 | 9.0k |
| NeuralRouter (hash MLP) | 0.770 ± 0.008 | 0.785 ± 0.006 | 0.108 | 0.846 | 0.478 | 101 | 10.5k |
| **LogReg char TF-IDF** | **0.866** [0.807, 0.916] | **0.875** | 0.085 | 0.899 | 0.652 | 563 | 4.4k |
| kNN char TF-IDF | 0.748 [0.672, 0.824] | 0.751 | 0.168 | 0.782 | 0.565 | 1259 | 3.8k |
| byte transformer | 0.627 ± 0.035 | 0.607 ± 0.045 | 0.095 | 0.700 | 0.420 | 1432 | 0.6k |
| ensemble LR+kNN+NR+TF | 0.824 ± 0.007 | 0.829 | 0.074 | 0.863 | 0.623 | 3984 | 0.4k |
| ensemble LR+TF | 0.877 ± 0.024 | 0.882 | 0.094 | 0.913 | 0.739 | — | — |

Paired bootstrap of accuracy differences on seed 0:
* LR − regex: +0.462 [0.361, 0.563], significant.
* LR − NeuralRouter: +0.101 [0.042, 0.160], significant.
* LR − transformer: +0.202 [0.109, 0.303], significant.
* 4-way ensemble − LR: −0.034 [−0.067, −0.008]. The equal-weight ensemble is significantly *worse* than LR alone,
  because the weak members dilute it.
* LR+TF vs LR (+1.1 pt mean over seeds, std 2.4): not significant.

Other findings:
* **Regex failure mode.** 55 of the 71 regex errors are "→ fast_chat". The length fallback catches every short
  general, creative or multilingual prompt (general→fast_chat 19, creative→fast_chat 13, multilingual→fast_chat 12).
  Mapping to the 6-class orchestrator task set does not help (0.403).
* **LR errors** are mostly fast_chat→general (4) and reasoning/creative→general.
* **Non-English is the weak spot** for every router (LR 65% vs 92% on English). There are only 23 non-English test items, so this estimate is noisy.
* **Cluster split vs random split.** LR scores 0.866 on the cluster split vs 0.868 ± 0.017 on random splits: no
  measurable gap. Because the prompts were written individually, even a random split has little overlap (table
  above). The prior 100% figure came from templated data, not from topic leakage.
* **Abstention.** AURC: ensemble 0.024, LR 0.027, NR 0.061, kNN 0.063, transformer 0.18. LR's selective accuracy is
  0.887 / 0.937 / 0.976 / 1.0 at 90 / 80 / 70 / 50% coverage. Abstaining on 20–30% of traffic makes the
  remaining decisions about 94–98% accurate.
* **Cascade.** Regex(margin ≥ 4) → LR(τ=0.5) → ensemble scores 0.857 at a mean of 831 µs. Regex answers 15%, LR 78%,
  ensemble 7%. Raising τ sends more traffic to the ensemble, but accuracy *drops* (0.840 at τ=0.9) because here the
  ensemble is weaker than LR. Escalation only pays when the later stage is actually stronger. At these latencies, LR
  alone is the sensible production choice.

### Cost-aware routing (test, simulated pool)
| policy | utility | regret vs oracle | success | $ / req | latency s |
|---|---|---|---|---|---|
| oracle (true class + difficulty) | 0.791 | 0 | 0.880 | 0.0046 | 4.38 |
| best fixed model (general-70b) | 0.676 | 0.114 | 0.731 | 0.0030 | 2.50 |
| regex → class's best model | 0.650 | 0.140 | 0.705 | 0.0028 | 2.65 |
| NeuralRouter EU | 0.756 ± 0.000 | 0.035 | 0.842 | 0.0045 | 4.06 |
| LR class-route (argmax) | 0.772 | 0.019 | 0.859 | 0.0045 | 4.24 |
| LR EU (soft) | 0.766 | 0.025 | 0.854 | 0.0046 | 4.24 |
| LR EU + escalation τ=0.5 | 0.766 | 0.024 | 0.853 | 0.0046 | 4.14 |
| ensemble EU + escalation τ=0.5 | 0.770 ± 0.002 | 0.021 | 0.855 | 0.0045 | 4.05 |

Paired comparisons:
* LR-EU − best fixed: +0.090 [0.067, 0.113], significant.
* LR-EU − regex: +0.116 [0.091, 0.142], significant.
* LR-EU − LR class-route: −0.006 [−0.011, −0.001]. Soft EU routing did **not** beat hard argmax routing for LR. It
  helped very slightly for NR and the ensemble (+0.002 and +0.004). The gain from modelling uncertainty is negligible here.

λ sweep (LR-EU): λ=0 gives 87.4% success at $0.0065 and 5.2 s; λ=30 gives 77.9% at $0.0024; λ=100 gives 68.9% at $0.0010. That is the cost–quality frontier.

Dynamic expert sets: see `cost_aware_test["*:dynamic_expert_sets"]` in the JSON (regret against the set oracle). With
γ=0.3, a pair is worth paying for only when the posterior is spread between classes served by different specialists.

### Bandits (3 seeds, 2000 rounds)
| policy (greedy on test) | test regret |
|---|---|
| LinUCB α=0.5 | 0.072 ± 0.013 |
| LinTS v=0.3 | **0.033 ± 0.011** |
| ε-greedy ridge | 0.042 ± 0.016 |
| supervised LR class-route (uses labels, for reference) | 0.019 |
| offline: logging policy (regex + ε) | 0.140 |
| offline: direct method | 0.071 ± 0.011 |
| offline: IPS-weighted ridge | 0.055 ± 0.018 |
| offline: DR pseudo-reward ridge | 0.065 ± 0.024 |

* **Learning curve** (LinUCB, `bandit_online.learning_curve`): test regret is 0.144 at t=100, 0.085 at t=400, and
  about 0.075–0.08 by t=1500–2000. Learning from reward alone reaches about 1.7–4× the regret of the label-supervised router.
* **Offline learning.** All three off-policy learners halve the logging policy's regret. DM, IPS and DR are within
  noise of each other with 3 seeds.
* **OPE error** for the deterministic EU-router target, |estimate − true| on the logged contexts: IPS 0.065, SNIPS
  0.029, DR 0.021, DM 0.028. For a target that agrees with the logger only at ε/6 rates, IPS variance dominates, as
  theory predicts. For the logging policy itself all estimators are within 0.01.
* **Self-improvement from label feedback** (`NeuralRouter.update`): test accuracy rises from 0.459 (40 seed examples)
  to 0.628 after 40 feedback events, 0.717 after 120, and 0.745 ± 0.028 after 246. That is close to the batch-trained
  NR (0.770), so online updates recover most of offline training.

## 4. Limitations (read before citing any number)
* **Author-written data.** One writer means one set of habits; real users are messier and the class mix is skewed
  differently (production traffic is probably dominated by fast_chat and general). Labels follow the guidelines but
  were never double-annotated, so no inter-annotator agreement is reported. 17 items are flagged ambiguous.
* **Small n.** 119 test items gives a CI half-width of about ±5–9 points. Only 23 test items are non-English, and several
  languages have 1–3 items in total. Per-language claims are not supported.
* **Simulated model pool.** Success, cost and latency tables are invented. Utility and regret results show how the
  routing logic behaves under those assumptions, nothing more. The pair-success model (γ) is a guess.
* **The transformer is under-trained** (226 examples, CPU, 20 epochs). Its poor showing says nothing about pretrained encoders.
* Latency was measured on a shared, heavily loaded 4-core CPU with other agents running. Use only the relative ordering.

## 5. GPU / production migration (RTX PRO 6000 96 GB or Databricks, Qwen3-scale)
1. **Embeddings.** Swap `CharTfidf` for a multilingual sentence encoder (e.g. a Qwen3-Embedding-0.6B / bge-m3-class
   model, fp16, about 1–2 GB VRAM, roughly 5–10k prompts/s batched on one GPU) and keep the LR or a small MLP head.
   Train the head on logged traffic. Keep the TF-IDF LR as a CPU fallback for when the embedding service is down.
   Decoder-scale routers (Qwen3-8B with a classification head via LoRA) only pay off once logged data reaches tens of thousands of prompts.
2. **Logging pipeline.** For every request, log (prompt hash, embedding id, router posterior, chosen model,
   *propensity*, latency, token cost, outcome signals: verifier pass, thumbs, regeneration, escalation). Write to a
   Delta table partitioned by day. Keep at least ε=5–10% randomised exploration, with propensities recorded, so that
   IPS/DR evaluation and offline policy learning (`bandit.py`) are unbiased.
3. **Policy updates.** Retrain the classifier nightly on new labels (user corrections, LLM-judge labels audited by
   sampling). Update the LinTS/DR reward model from the logged bandit table. Ship a new policy only if its DR estimate
   beats the incumbent with a CI that excludes 0 (`metrics.paired_bootstrap`) *and* it holds on a frozen, human-labelled
   multilingual test set built like this one (cluster-split, overlap-audited).
4. **Real cost and success tables.** Replace `_POOL` with measured per-class success (from verifiers in
   `vincent.verifiers` and from judges), real $/token from provider price sheets, and measured p50/p95 latency.
   Recompute λ and μ from the product's actual budget.
5. **Serving.** The router runs in front of `orchestrator.CHAINS`. `TO_ORCH` maps creative and multilingual to the
   existing `general` chain until dedicated chains exist. Wiring it in requires a change to `orchestrator.py`, which
   this workstream was not allowed to make. The suggested integration: call `LogRegRouter.proba` and fall back to
   `classify_intent` when max p < 0.5 or the router is unavailable.
