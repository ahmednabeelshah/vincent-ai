# Delayed evidence for bank selection and revision

Supplementary development study based on bab6139dfe0d347875712c50a7cd6af371dcb041. Codex implements and reviews. Only standard GitHub public CPU runs synthetic examples under measured admission. No local numerical experiments, private datasets, acceptance panels, model bytes or exceptions. The four sources are simulated. This does not select actual Vincent peers.

## Hypothesis and design before evaluation

Can a shared recurrent scorer infer which source to trust separately for each relation and revise a previously generated path when new demonstrations arrive? Each of three relations has four competing source tables. Each calibration record supplies four independent proposed symbols and one observation. A latent reliable source switches with probability .12 to another uniformly chosen source during training. The observation comes from it with probability .76 and otherwise from one of the other three. Multiple proposals can match by chance. Only the match bits and fraction matching reach the shared per-source GRU. No source ID, true source or switch flag is an input. Marginalize over every source giving the correct query symbol for training. All symbols and records are procedural. The transition table for evaluation is independent of the demonstration proposals.

Use 192 updates of 48 episodes per seed (2131, 2237, 2341). A common recurrent draft observes all but the last four demonstrations. Evaluate all policies against the final environment, including after a source switch. Each selected source per relation is held fixed for the rollout. Start from a given symbol and follow the program using predicted previous symbols. No gold intermediate feedback. Program execution, equality features, access to the four tables and the number of steps are explicit priors. This tests learned routing and evidence-driven revision. It does not test learned stopping, spontaneous introspection or autonomous discovery of the transition algorithm.

Per seed, use four new 384-episode panels. IID uses training dimensions (length 12, alphabet 11, depth 3). Longer panels (length 24, alphabet 19, depth 7) use no change, a change with three records remaining or a change on the final record. Each forced change affects every relation. Compare the updated GRU with the draft, shuffled new records across episodes, equal-weight count, fixed .6 recency decay and the exact training-law Bayesian filter without regime labels. Check split versus uninterrupted GRU and source permutation equivariance. Controls use the same generated episodes. Training costs differ, so make no compute or timing superiority claim.

Primary score is entire path exactness. Report final-only hits, first errors, gains, spoiled previously correct paths and source accuracy. Require more exact paths than draft and shuffled evidence on IID and three-record change for each seed for an evidence-use signal. For a candidate, additionally require no spoiled draft paths in any panel and no panel below the best count, decay or filter control in each seed. A failed gate requires diagnosis and independent fresh validation of any revision. All comparisons exploratory, no scientific acceptance or promotion.

## First result and failure diagnosis

[Run 50249209195](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50249209195) and review 50249209079 succeeded at 9cd82b6bf7356632faf9d7943bb8b1a7e9f1c7e5. [Receipt](bank-public-50249209195.json). Each cell counts complete paths out of 1,152, summed over three seeds.

| Environment | Draft | GRU | Shuffled | Count | Decay | Filter | GRU fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | 380 | 737 | 123 | 483 | 732 | 743 | 427 / 70 |
| Stable | 851 | 868 | 44 | 1151 | 823 | 930 | 211 / 194 |
| Three new observations | 0 | 561 | 29 | 0 | 523 | 551 | 561 / 0 |
| One new observation | 0 | 37 | 32 | 0 | 58 | 18 | 37 / 0 |

The evidence-use criterion passed in every seed. Reject the candidate. The stable case hid 194 losses behind a net gain of 17. Pooling was much stronger there but failed on forced switches. The last-record regime used too little new context to separate noise and change reliably with the learned rule. Zero losses on switch cases are vacuous because the shared early draft never solved them. Changes in context length, alphabet and depth are bundled, so do not attribute differences to depth alone.

## Follow-up protocol before fresh evaluation

Test a common change point across relations. Assign equal prior mass to no change, independent Markov tracking, and one switch uniformly distributed over internal boundaries. Calculate likelihoods using the training noise law and combine the three relations in log space. The hybrid uses the GRU for the Markov conditional. A fully analytic control uses its exact posterior. Also remove cross-relation sharing, replace other relations' evidence with another episode, and guard revisions by requiring at least .95 model probability per relation. This score is not calibrated confidence. Compare the same early draft, recurrent, Markov and pooled controls. Confirm by brute-force enumeration on a small independent case.

Use fresh initialization and training seeds 2437, 2539, 2647 with identical update budgets. Keep IID dimensions. Long cases now use 26 records, alphabet 23 and eight steps. An additional stress case assigns stable, three-record and one-record regimes randomly to different relations in every episode. No input identifies the regime. Predeclare a cross-relation signal if hybrid beats both local and mismatched in all three seeds on three-record and one-record changes. Test transport separately on asynchronous changes. Keep the same strict no-loss requirement for any candidate and require at least as many complete paths per panel and seed as the strongest analytic or simpler control. Record paired wins and losses, not just averages. No tuning on these fresh development outcomes.

## Cross-relation result

[Run 50249539189](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50249539189) and review 50249538950 passed at f49f8c8841b2209edc9c4b9b48f353c51ced3b21. [Receipt](bank-public-50249539189.json). Brute-force checks passed in all jobs. Exact paths out of 1,152 per row.

| Context | GRU | Local | Mismatched | Hybrid | Analytic | Guarded | Hybrid spoiled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IID | 714 | 713 | 700 | 711 | 711 | 433 | 46 |
| Stable | 909 | 1065 | 1108 | 1133 | 1134 | 1120 | 17 |
| Three new records | 521 | 450 | 768 | 798 | 798 | 201 | 2 |
| One new record | 15 | 0 | 241 | 369 | 369 | 0 | 0 |
| Mixed timing | 216 | 111 | 155 | 17 | 17 | 10 | 3 |

The cross-relation signal passed on the synchronized cases in each seed. It failed to transfer to mixed timing, and the analytic comparator matched or exceeded every aggregate hybrid result. No advantage attributable to neural tracking was demonstrated. Guarding cut stable losses from 17 to zero but still spoiled one IID example and recovered no one-record changes. Neither candidate qualifies.
## Why fixed-time shuffling is an incomplete control

In each synchronized panel above, every episode changed at the same step. Rolling peers across episodes keeps the change time intact. It removes instance-specific evidence but still gives the router information about a shared schedule. This makes it a demanding comparator and a poor null for the absence of timing information. A separate test must randomize timing within a panel and preserve the timing marginal while breaking episode alignment. The asynchronous panel also couples fixed, early and late changes by construction. It should not be interpreted as general independent switching.

### Paired timing test before evaluation

Use fresh GRU training seeds 2731, 2843 and 2953. For each seed generate 512 paired episodes with 20 calibration records, 17 symbols and seven transitions. Change exactly once per relation, one to four records before the end. Draw each time independently or copy relation zero's time to all relations. Keep old and new sources, noise draws, proposals, query program, start and transition tables identical across each pair. The common draft and final answers must therefore be identical. Use the unchanged hybrid, recurrent, analytic, local and mismatched policies. Add controls given the correct uniform timing support but no regime flag. They assume a common event, independent events, or average the two posterior predictions under equal prior odds. This last policy compares timing evidence across relations before sharing. Reuse no test episodes.

Require the hybrid to beat mismatched and local controls for every seed on the random common condition to support the sharing hypothesis. Require the mixture to beat the wrong structural assumption in each condition and finish within five percentage points of the correctly specified assumption in both conditions per seed to support adaptive sharing. The benchmark is deliberately favorable to the known-support controls. These are mechanistic screens, with no qualification, native transfer or superiority inferred.

## Random timing and decision

[Run 50249804290](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/50249804290) and review 50249804181 passed at 6970cdbb09d295e38c5f7b38d6362336ba518572. [Receipt](bank-public-50249804290.json). Each row totals 1,536 seven-step paths. The two rows reuse the same episodes with only timing coupling changed. Do not pool them as independent observations.

| Timing | GRU | Local | Mismatched | Hybrid | Analytic | Known shared | Known local | Known mixture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common | 544 | 458 | 682 | 877 | 877 | 965 | 936 | 958 |
| Independent | 409 | 281 | 634 | 761 | 766 | 901 | 923 | 926 |

The hybrid beat the local and mismatched conditions on common timing for all three seeds. The correct timing support accounts for much of the opportunity. Even mismatched episodes convey that a switch was recent. Independent here still puts every change within the last four records, unlike the previous mixed panel with a stable relation. The adaptive analytic mixture beat the incorrectly coupled known-support control in all six comparisons. Its largest deficit relative to the correctly specified assumption was five paths out of 512. Mean inferred common-event weight ranged from .648 to .659 in the common condition and .339 to .354 in the independent condition. This supports adaptive sharing given that narrow timing prior. The experiment cannot test preservation of correct drafts since none succeeded under either timing intervention.

**Keep the analytic mixture as an experimental comparator. Do not promote the neural or hybrid approach.** Future work should learn the hazard and observation noise on independent streams with unseen rates, partial switches, no-change episodes and missing feedback. Freeze confidence calibration before evaluating. Match the analytic control's information and report per-example spoiled paths, including stable cases. A future native integration would need a separately justified mapping from real bank signals to demonstrations and independent admission. No claim of native learned self-correction, acquisition, trading ability or speed.

The nine training runs used a 589-parameter shared scorer, two admitted CPU cores per process and procedural train and test sets. The final three seeds ran sequentially in one process. Receipts include timings, peak process RSS, resource bounds, seeds, model hashes and aggregate paired results. All nine panel digests were independently recomputed from the stored JSON. The separate public Phase 3 result [50244771731](phase3-aggregate-50244771731.json) was reconciled from logs and the archive on the scientist branch. Its retention failures concern training, distinct from losses after inference-time revision here.
