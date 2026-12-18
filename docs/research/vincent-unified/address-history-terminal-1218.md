# Matched addressing/full-history terminal receipt
Run 50208574316, exact source 85220d2fbd62aabc472e5d821fa96d1108b7ce36, three jobs success, 15 matched arms. Parameter inventory 41576, 600 updates, 345600 events per arm per seed. Data digest c2320570ca73c3769a567959d9111752c1ce04b4ac39bed00eb8200468d48489. Raw records in address-history-public-50208574316.json.

| Arm | exact /3840 | CF both /960 | mean train s | mean eval s | peak RSS mean KiB |
|---|---:|---:|---:|---:|---:|
| full_recurrent | 202 | 0 | 6.088 | 0.2017 | 437628 |
| keyed_attention | 1741 | 235 | 7.267 | 0.2521 | 438121 |
| anchored | 2699 | 548 | 12.452 | 0.3766 | 442493 |
| dual | 2671 | 526 | 13.606 | 0.4149 | 444973 |
| dual_history | 2699 | 522 | 13.919 | 0.4281 | 445555 |

Interpretation: compare dual and dual_history directly, which have identical write mechanism but different read bank. Their read attention computation is not FLOP matched. More historical states may introduce retrieval interference; this is not proof of generic memory superiority. Fixed known eight-key grammar, output two tokens, three initializations sharing one public panel; no natural-language or cross-domain generalization, adaptive depth, actual weights or trading intelligence claim. Native-shaped latent memory shadow is distinct and unqualified; corrected source 6e3e13fd469ee800a4d94e5b892935c2482dad88, workflow 50208985790, pending when recorded. Native decision diagnostic remains coordinator-only. Preserve all 27 native banks and actual checkpoint; no promotion or private job submission.