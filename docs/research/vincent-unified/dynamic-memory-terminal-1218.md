# Dynamic memory terminal evidence and failure analysis

Corrected immutable source cf03c7c5b86fadc4a9760ecda62426d4b0d45d70; GitHub 50207595373, terminal SUCCESS jobs 154843937021/154843936591/154843937076. See dynamic-public-50207595373.json for exact raw sanitized records, admitted memory, fingerprints and task/depth/counterfactual scores. All 15 arms completed with exact matching within each seed (40804 parameters, 400 steps, 128000 events, 25600 target tokens), 3 seeds, shared independent panel digest ea37fa02a31633a166a759d063e27d5d93488bb2a39bbbcee5bbbab60f62ef5f. Each process also passed disabled/zero residual identity, nonzero projection gradient, isolated update and state roundtrip. No actual-model result.

| Arm | IID12 /960 | depth16 /960 | depth24 /960 | burst24 /960 | Total /3840 | CF both /960 | Mean train s | mean eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full recurrent | 729 | 689 | 526 | 537 | 2481 | 393 | 2.003 | .08785 |
| attention | 762 | 629 | 317 | 416 | 2124 | 369 | 2.126 | .09394 |
| persistent | 232 | 206 | 242 | 229 | 909 | 34 | 2.006 | .08581 |
| recurrent | 230 | 195 | 234 | 230 | 889 | 29 | 1.989 | .08623 |
| gated | 233 | 183 | 222 | 186 | 824 | 17 | 3.153 | .13253 |

Full recurrent gains 357 correct overall but loses IID12 33 and some tasks; no global noninferiority. In depth24, full recurrent 526 vs attention 317; burst24 537 vs 416. Gated loses both full-history baselines in each seed; mean stored read slots 4 vs 28 at length24, but peak process RSS 420188 vs full recurrent 418700 KiB, no actual RAM advantage. Gated zero overwritten-fact counterfactual pairs correct of 192; full recurrent 129/192. Gated mean loss finishes ~1.075 vs full recurrent .298. This suggests optimization/representation failures, not proof of exact failure mechanism; no write-entropy or gradient instrumentation yet. Fixed output vocabulary, known event schema and train/test tasks overlap in grammar; not actual generated free text, abstraction or cross-domain transfer. Three initialization seeds share same panel; cannot infer population confidence as if 3840 independent tasks.

Reject anonymous gated compression. Retain full recurrent as strongest aggregate control, not a native promotion candidate. Refine with stable learned key addresses and dual-timescale memory on fresh six-key grammar, code 7273f3c6342db785fc217186455aa29967bc75ec, workflow 50208203732. This tests a mechanistic hypothesis rather than optimizing against previous evaluation. No private data, no paid compute. Native decision probe remains coordinator-only; do not attach memory to parent until independent validation and actual-mode parity.
