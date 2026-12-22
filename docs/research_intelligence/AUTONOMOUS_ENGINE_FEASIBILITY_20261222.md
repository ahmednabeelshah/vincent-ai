# Complete autonomous intelligence engine: independent feasibility audit of the 35 requirements (2026-12-22)

Status: ASSESSMENT ONLY. No live system was changed, nothing was activated, no controller was stopped or replaced, no compute was submitted by this document. It answers the request to examine all 35 requirements against Vincent's actual architecture, evidence and infrastructure before building anything.

## What exists today (from receipts, not from plans)

* Live scheduler: the Cloudflare Worker (version 136, deployment 5397d509, native policy v2, no expiry, paid_compute false) with a FIVE minute cron per the coordinator receipt on issue 19. The request says the external cron is 15 minutes. These disagree; the engine must be written to the real schedule, and a 15 minute window rule needs the owner to confirm which cron is authoritative.
* Provider gates: quota availability endpoint unverified (unknown stays held), protected journal unresolved, reconcile returned "not authorized or not provisioned", Telegram delivery unconfirmed, GPU provider capacity unverified, reviewed GPU admission record not current for the existing GPU workload. A10G campaign run 1078800397023371 (job 896579677800309) was admitted and is waiting for capacity.
* V4 coding helper uses a pinned public model (Qwen2.5-Coder 1.5B). That is an external AI model. It conflicts with the requirement "no external AI models in autonomous operation" and its latest output was rejected (MODEL_OUTPUT_REJECTED, issue 8). It is not native intelligence evidence.
* Native evidence (the only thing that measures intelligence): pilot v3.1 on the 617,426,443 coefficient parent with 73,586,059 trainables: teacher forced token accuracy about 0.761 but letter accuracy at chance (0.25) and generated exact 0; lane D adaptive weighting failed qualification (letter accuracy 0.2419 versus 0.25 chance, generated exact 0, parent unchanged). Stand-in studies (gapA 48 jobs, gapB 106 jobs) found content weighting and rehearsal move whole number accuracy modestly and bank contribution on the stand-in is real; none of this is native evidence. The progressive A10G campaign is the first native test of those mechanisms.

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

## What I will and will not do

* I will not build a second controller or change the live Worker, cron, policy or Telegram wiring; the coordinator owns them, and the earlier owner instruction not to interfere still applies. Activation of anything live needs an explicit owner decision that names who owns it.
* I will keep running the native research side: the A10G campaign, then use its result to decide the next pre-registered experiments.
* A research ledger and bottleneck ranker (requirements 9, 10, 21, 22, 30) is the first piece that is both missing and buildable without touching live systems. It reads existing receipts, writes only to my branch, and exposes a JSON file the existing controller can consume. It is not started until the owner confirms the split below, to avoid duplicating the coordinator.

## Decision requested

Who owns the live engine? Option 1 (recommended): the coordinator keeps the live Worker and scheduling; I deliver the ledger, bottleneck ranker, hypothesis generator and native evaluation suite as tested modules plus the native experiments, and the coordinator integrates. Option 2: I take over integration of the live controller, which means pausing the coordinator's overlapping work first.
