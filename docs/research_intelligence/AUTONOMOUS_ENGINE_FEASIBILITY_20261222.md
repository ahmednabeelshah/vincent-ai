# Complete autonomous intelligence engine: independent feasibility audit of the 35 requirements (2026-12-22)

Status: ASSESSMENT PLUS SPLIT DECISION. The owner chose option 1: the coordinator keeps the live Worker, scheduling, quota and Telegram; this branch delivers tested research modules and the native experiments. No live system, cron, Worker policy, controller or Telegram wiring was changed by this document or by the modules below, nothing was activated, and no compute was submitted.

## What exists today (from receipts, not from plans)

* Live scheduler: the Cloudflare Worker (version 136, deployment 5397d509, native policy v2, no expiry, paid_compute false) with a FIVE minute cron per the coordinator receipt on issue 19. The request says the external cron is 15 minutes. These disagree; the engine must be written to the real schedule, and a 15 minute window rule needs the owner to confirm which cron is authoritative.
* Provider gates: quota availability endpoint unverified (unknown stays held), protected journal unresolved, reconcile returned "not authorized or not provisioned", Telegram delivery unconfirmed, GPU provider capacity unverified (reviewed_gpu_workloads: provider_capacity_verified false), reviewed GPU admission record not current for the existing GPU workload.
* A10G progressive campaign run 1078800397023371 (job 896579677800309, commit 987b9574): admitted and submitted free, then ended INTERNAL_ERROR/FAILED after about 27 minutes with task_execution_ms 0, quota_signal true and provider_quota_denied true. The notebook never executed: no startup gate ran, no training happened, no measurement exists, the parent checkpoint was never touched. This is a provider capacity refusal, not a scientific result. It was not retried.
* V4 coding helper uses a pinned public model (Qwen2.5-Coder 1.5B). That is an external AI model. It conflicts with the requirement "no external AI models in autonomous operation" and its latest output was rejected (MODEL_OUTPUT_REJECTED, issue 8). It is not native intelligence evidence.
* Native evidence (the only thing that measures intelligence): pilot v3.1 on the 617,426,443 coefficient parent with 73,586,059 trainables: teacher forced token accuracy 0.761, of which a format only baseline already explains 0.7606 (so most of it is format learning), letter accuracy given the gold trace 0.246 against chance 0.25, generated exact 0; lane D (run 554421616622376, independent terminal receipt) reached native matched letter accuracy 0.2419 against 0.25 chance, step 0 0.2298, generated exact 0, parent unchanged. Stand-in studies (gapA 48 jobs, gapB 106 jobs) found copy and derive token weighting (+0.0535, +0.0771) and true response rehearsal (+0.036, +0.0726 over the swapped null) supported narrowly, while the frozen stand-in banks were not shown useful (BANKS_NOT_SHOWN_USEFUL); none of this is native evidence.

## Verdict per requirement

Legend: BUILD = can be implemented and verified on free CPU now; EXISTS = already present, extend rather than rebuild; GATED = needs an owner, provider or compute condition I cannot create; REFRAME = as worded it is not scientifically supportable, a testable version is given.

| # | requirement | verdict | note |
|---|---|---|---|
| 1 | restore original adaptive research engine, keep history | EXISTS/BUILD | history is on branches research/codex-adaptive-neural-intelligence, research/adaptive-functional-fusion and others; a read only inventory and a ledger import can preserve it without moving anything |
| 2 | unify controllers | GATED | the live controller is owned by the coordinator agent; unification means changing the live Worker, which needs coordination, not a parallel controller |
| 3 | keep external cron, no internal scheduling | EXISTS | agree; note the 5 versus 15 minute discrepancy above |
| 4 | maximize work per window without queueing | BUILD | a window budget with checkpointed state and idempotent steps; training itself cannot fit a window (an A10G run is hours), so windows plan, evaluate, ingest and submit, and long jobs are submitted not awaited |
| 5, 7 | hypothesis generation and independent experimental design | BUILD (bounded) | evidence driven generation from a ledger of measured results with pre-registered specs and matched nulls is feasible; open ended invention without a model is not, it can only recombine registered mechanisms |
| 6 | frontier AI-like reasoning as objective | REFRAME | not a measurable target; use held out generated answer accuracy, whole number copy and derive accuracy, retention and generalization on verified task families, reported per release |
| 8 | automatic training and evaluation | EXISTS/GATED | campaign notebooks and receipts exist; submission needs provider capacity and admission records |
| 9 | persistent research memory | BUILD | append only ledger keyed by experiment id with source commit, config hash, metrics and verdict; replaces ad hoc handoff text |
| 10 | discover new directions when stagnating | BUILD | stagnation = no qualified gain in N matched experiments; then rank untried mechanisms by measured bottleneck, never repeat failed arms (list is kept) |
| 11, 12, 25 | cumulative, adaptive learning, meta-learning | REFRAME | cumulative learning is retained checkpoints plus ledger; meta-learning means learning which mechanism families win per bottleneck, a bandit over registered families, testable on the ledger |
| 13, 14, 15 | self-diagnosis, self-healing, self-correction | BUILD/GATED | diagnosis and retry classification are buildable; credential, quota and OAuth recovery are owner gated and must fail closed |
| 16 | autonomous source code improvement | REFRAME | without any external model this is search over a registered change space (hyperparameters, loss weights, scope) validated by tests and matched nulls; free form code writing by a 617M native model is not supported by any current evidence |
| 17 | independent validation and rollback | BUILD | candidate namespace, atomic compare and swap promotion with separate approval, parent immutable (design exists in the campaign module) |
| 18 | research across the entire native architecture | GATED | A10G campaign covers the 73,586,059 trainables; the 543,840,384 persistent coefficients need a reviewed reversible conversion (RTX PRO 6000 class) |
| 19 | banks and expansion blocks cooperate | BUILD/GATED | omission and permutation probes exist (lane C read only job READY); training them jointly is the campaign's full stage |
| 20, 27, 34 | retention, continual acquisition, consolidation | BUILD | retention CE and rehearsal arms are already measured; consolidation needs candidate checkpoints, which need custody |
| 21, 22, 30 | adaptive compute, bottleneck ranking, intelligence per compute | BUILD | rank by (measured gain on target metric) per measured step seconds, from the ledger |
| 23 | durable cumulative checkpoints | GATED | no authorized tool exists for me to create the candidate namespace; custodian action needed |
| 24 | comprehensive benchmarking | BUILD/EXISTS | verified task families and held out program sets exist; breadth beyond them is new work |
| 26, 35 | plasticity and specialization | REFRAME | testable as scope and bank ownership experiments (adapter versus full, bank ownership); not a separate subsystem |
| 28, 31 | emergent capability discovery, causal reasoning, curriculum | REFRAME | emergence is detected as a metric crossing chance on held out tasks; causal reasoning is a task family to add and measure; automatic curriculum is a generator with verified answers |
| 29 | scientific self criticism | BUILD | already practiced: pre registration, matched nulls, guard metrics, no significance claims on one seed |
| 32, 33 | dynamic expansion and pruning | GATED/REFRAME | expansion beyond 617,426,443 and pruning are architecture changes that need reversible conversion and a retention proof first; not before native A10G results justify them |
| operating | no external models, free only, Telegram, quota recovery | EXISTS/GATED | V4 helper violates the first; Telegram and quota recovery are open per coordinator receipts |

## Owner decision (recorded)

Option 1 chosen: the coordinator keeps the live Worker, scheduling, quota and Telegram. This branch does not build a second controller, does not touch the cron, and does not take over the live engine.

## What is delivered on this branch under that split (requirements 9, 10, 21, 22, 30 and the never-repeat part of 29)

* vincent/research_ledger/ledger.py: append only, hash chained JSON lines store. Any edit, deletion or reorder of past records breaks the chain on load. Stand-in and native evidence are separate scopes.
* vincent/research_ledger/rank.py: bottleneck ranking from the latest native measurement scaled by chance level (unmeasured metrics rank first), mechanism priority as shrunk expected gain times headroom per compute hour (stand-in gains count half and only as priors; a mechanism has native support only from a native record), stagnation detection over completed native experiments, and the never-repeat list. Baseline measurements and provider failures (infrastructure flag) are not tested hypotheses and never count toward stagnation or bans.
* vincent/research_ledger/propose.py: deterministic pre-registered experiment specs (arms, thresholds, guards, futility) from the ranking. Every spec carries submits_compute false. It is a proposal the coordinator controller may admit, never a submission.
* research/ledger/ledger.jsonl and catalog.json: seed ledger of 19 records rebuilt by research/ledger/build_seed.py from the documented gapA, gapB, v3.1, lane D and campaign receipts. The first 18 records are unchanged; record 19 is the provider denial of run 1078800397023371 as an infrastructure outcome.
* tests/test_research_ledger.py (12 tests) runs in the offline contracts workflow. Python standard library only: no model, no network, no torch.

What it does not do: it does not generate novel mechanisms (it recombines the registered catalog), it does not run anything, and it contains no evidence of native intelligence improvement. The only native test of the weighting and rehearsal mechanisms is the A10G campaign, which has not executed.

## What I will and will not do

* I will not build a second controller or change the live Worker, cron, policy or Telegram wiring.
* I will keep the native research side: the A10G campaign, then use its result to decide the next pre-registered experiments.
* A rerun of the campaign needs verified provider capacity. The research-v1 route lists prepare_retry and submit_retry, but a retry into a quota denial would fail the same way, so none is made until capacity is verified or the owner says otherwise.
