# Round 6 • Adaptive intelligence

**Decision on 17 December 2026 — hold all learning candidates.** The original V9B scores remain 12/176 historical and 1/36 development. There is no Round 6 actual-model score. The independent challenge is sealed.

[Protocol and comparative results](protocol.md) · [Research sources](literature.md) · [Private execution guide](execution.md) · [Exact review records](receipts.json) · [Synthetic measurements](screen.json)

## What changed

* [Learning interventions](../../../experiments/v9b_round6/repair.py) isolate the first wrong prediction, output head, bank-specific credit, representation alignment and the optimizer's actual effect on replay. The [diagnostics](../../../experiments/v9b_round6/evaluation.py) separate parsing, generation and conditional token errors. A [gradient probe](../../../experiments/v9b_round6/interference.py) measures where replay and router supervision conflict.
* [Recovery](../../../experiments/v9b_round6/recover.py) validates existing Round 4 candidates without training. [Parity](../../../experiments/v9b_round6/parity.py) compares three disposable updates per eligible arm, then checks generation. No accelerated path becomes a default.
* [Data screening and the rule curriculum](../../../experiments/v9b_round6/data.py), [training](../../../experiments/v9b_round6/training.py), [immutable state](../../../experiments/v9b_round6/lineage.py) and the [controller](../../../experiments/v9b_round6/controller.py) support bounded, reviewed stages. The controller recommends comparisons. It cannot submit jobs, write production weights or open acceptance.
* These changes are isolated. To return to the original path, use the unmodified native FP32 reentrant trainer and reference decoder. Keep private experimental journals separate and read-only after closure.

## GitHub Actions

Each row is a distinct notebook source review. Every pinned review passed 83 checks across three suites. The CPU totals below are per revision. They overlap and should not be added. The final CPU revision passed 4 scope, 3 tokenizer/rank/hash, 21 native, 19 Round 5 and 49 regression tests. Its last regression process used four cores, 13,350,122,086 bytes of admitted address space and 672,120,832 bytes peak resident memory.

| Source | Commit | Review | CPU | CPU tests |
|---|---|---:|---:|---:|
| Rejected recovery | [`40a683a5`](https://github.com/ahmednabeelshah/vincent-ai/commit/40a683a5069ea927eb60a3ab32cc3d0018ffd21c) | [49940693936](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49940693936) | [49940694072](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49940694072) | 71/72, failed |
| Recovery | [`596c838a`](https://github.com/ahmednabeelshah/vincent-ai/commit/596c838add9400448997bd97def9518cdfe24792) | [49941014777](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941014777) | [49941014744](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941014744) | 72/72 |
| Parity | [`6bbb9cd6`](https://github.com/ahmednabeelshah/vincent-ai/commit/6bbb9cd60813957713c2ba23baab098fe63aefba) | [49941449564](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941449564) | [49941449569](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941449569) | 82/82 |
| Old diagnostic | [`5520bbcf`](https://github.com/ahmednabeelshah/vincent-ai/commit/5520bbcf256e29e3e7d75537ef4e123f1f297bb3) | [49941709063](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941709063) | [49941709061](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941709061) | 85/85 |
| Old pilot | [`3dee9287`](https://github.com/ahmednabeelshah/vincent-ai/commit/3dee928731a123ef2e0b08d1bfcb37d342413697) | [49941964895](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941964895) | [49941964698](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941964698) | 87/87 |
| Historical | [`98b1c9af`](https://github.com/ahmednabeelshah/vincent-ai/commit/98b1c9af78f7fb9c43fd8110de1cd26f7a7e3028) | [49942154842](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49942154842) | [49942154905](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49942154905) | 87/87 |
| Independent | [`044ae217`](https://github.com/ahmednabeelshah/vincent-ai/commit/044ae2174145e71f2944ab489aa27f1c231d5a27) | [49942476425](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49942476425) | [49942476367](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49942476367) | 87/87 |
| Retired remainder | [`554d9913`](https://github.com/ahmednabeelshah/vincent-ai/commit/554d99137e8e20ba2dacb31bd80c7c518e90ec50) | [49942699629](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49942699629) | [49942699635](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49942699635) | 92/92 |
| Diagnostic | [`954cd80e`](https://github.com/ahmednabeelshah/vincent-ai/commit/954cd80eed490a54c4fb5941f099952221bc83ef) | [49943193458](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49943193458) | [49943193611](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49943193611) | 96/96 |
| Pilot | [`077eb470`](https://github.com/ahmednabeelshah/vincent-ai/commit/077eb4709be97643a0f3db35cbb69add7301eba4) | [49943519820](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49943519820) | [49943519825](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49943519825) | 96/96 |

The first CPU run caught incorrect AdamW state ordering on restart. Recovery now restores the original parameter order and native step field order. The revised test also compares the moment values for each named parameter. [Run 49941014744](https://github.com/ahmednabeelshah/vincent-ai/actions/runs/49941014744) then completed the single three-seed, seven-arm screen. Head and replay protection each scored 16/24 against 15/24 for control. Both lost one control success on seed 47. No scaled follow-up or real improvement follows from these results.

## Continuation

The integration coordinator owns the other 27 paired generations and its own training check. First reconcile parent 403391686720982 and read its application result. If a verified Round 4 state is available, finish its paired development panel. Otherwise prefer the current no-update diagnostic after admission. Resolve any remaining distinct numerical discrepancy before private learning. See [execution.md](execution.md) for the exact sequence and which entries must remain closed.
