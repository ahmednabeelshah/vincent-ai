# Addressed memory terminal receipt
Run 50208203732, exact source 7273f3c6342db785fc217186455aa29967bc75ec, all three jobs success; all 15 arms match parameter inventory 41190, 400 updates, 179200 events and 25600 target tokens per arm/seed. Data digest 168b53c6a2ba39a077813783e23eb6af01fadb8b5701bc3582fc110dc8338c86. Raw receipts and task-specific results in address-public-50208203732.json.

| Arm | exact /3840 | CF both /960 | mean train s | mean eval s | peak RSS mean KiB |
|---|---:|---:|---:|---:|---:|
| attention | 1028 | 83 | 3.138 | 0.1443 | 424724 |
| full_recurrent | 393 | 6 | 2.955 | 0.1361 | 424581 |
| gated | 492 | 13 | 5.293 | 0.2181 | 427915 |
| anchored | 2666 | 524 | 5.525 | 0.2310 | 427075 |
| dual | 3029 | 632 | 6.260 | 0.2584 | 428969 |

Addressing supplies a structured inductive bias: observed key embeddings route writes, dual occupancy traces preserve early evidence. No hidden label, future event, or oracle used at inference. Baseline attention and recurrent history receive all events but lack same addressing bias; do not infer compression superiority. Stronger same-address full-history comparator was already committed at 85220d2fbd62aabc472e5d821fa96d1108b7ce36, run 50208574316. Recover all seeds and verify. The new 8-key panel is distinct from both previous panels; compare within each run only, never across grammars as a speed/quality claim. No native attachment or actual learning. All previous failed experiments and immutable parent preserved.