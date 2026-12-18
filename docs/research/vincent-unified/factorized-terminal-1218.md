# Factorized correction terminal receipt
Source f7f3dfa9117210e7a8207bfed48078b10d329118 workflow 50212591233 four jobs SUCCESS; 3 seeds *4 arms, plus six hard-cap/replay tests. Exact records in factorized-public-50212591233.json. New fresh panel differs from 50212006726; compare within this run only. Three seeds share the same evaluation panel.

| Arm | Params | IID /768 | Longer /768 | Novel key-value /768 | CF both /768 |
|---|---:|---:|---:|---:|---:|
| factorized | 1343 | 413 | 312 | 168 | 209 |
| uniform | 1343 | 354 | 243 | 335 | 66 |
| content_history | 1279 | 768 | 764 | 655 | 763 |
| original | 5048 | 295 | 202 | 137 | 27 |

The factorized full-content-history comparator wins every seed on IID, longer and counterfactual; 655/768 novel-pair generalization, better but not mastery. It is also smaller than the compressed candidate and faster on these short panels. Key/value separation and query-selected order appear useful, but causal native hidden representations and query/write boundaries differ from the synthetic classifier. Reject fixed slot compression for now. Keep opt-in latent implementation as engineering control, not approved intelligence mechanism. New candidate CausalContent reads strictly prior native hidden states, learned selective-write scores, no oracle key or query boundary; augmented native reference and single-stream cache have bounded public parity/audit test. Existing accelerated reference path remains unchanged by default. No actual-model promotion or private weights.

Capacity gate and deterministic stage plan tests passed; the native DurableJournal v1 hard cap remains unsolved. No permission or capacity override. Exact source/registry/current review required for future actual diagnostic.