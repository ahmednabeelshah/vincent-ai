# Cheaper training scope and faster CPU execution (2026-12-21)

Status: PRE-REGISTRATION written before any scope result. Results are appended in a later commit of this file.

Native pilot (owner authorized exactly once): job 971774479764683, run 847263692154907, started 2026-12-21 about 14:03 UTC, commit 7326986816790bed9a5e89da0550a3b45e728feb, reviewed research CI 50813694173, cpu_prepare READY before submission, free CPU, no GPU, no paid compute, no checkpoint write. Coordination notice posted on issue 19. The other account works on research/neural-adapter-weight-controller-20261221; no file of this branch overlaps it and no native execution was running when this job was submitted.

## Why a cheaper scope matters (measured, full size fixture, random weights, local 4 core CPU)

* forward batch 8, sequence 128: 3.55 s. Per layer: 1.14 s (layer 0), 0.81 s (layer 1), 1.56 s (layer 2, 44 percent).
* dequantizing all 518,578,176 int8 weights costs 0.43 s per forward (12 percent) because the model dequantizes on every call.
* bf16 autocast forward: 1.33 s (2.7x faster) on this CPU (it has AMX); logits deviation on random weights max abs 0.0097, mean abs 0.0016 against a logit std of 0.576, top-1 agreement 97.7 percent. This is NOT quality evidence on the real parent (random weights, low margins). It cannot be adopted for training without a paired quality check on the real parent. The Databricks CPU type is unknown, so no speed claim for Databricks is made.

## Scope hypothesis

Training only the last layer (plus final norm, lm_head and mechanism parameters, embedding and lower layers frozen) lets the frozen prefix be computed once per example and cached (exact: same tokens give the same prefix). The full recipe draws 64,000 examples from a pool of 2,400 programs, so each program is seen about 27 times: caching the prefix removes about 56 percent of the forward cost on every repeat and the whole backward through layers 0 and 1.

## Pre-registered rule for scope (digit encoding, trace format, 2000 steps, batch 32, 2400 programs, seeds 0 to 2, the same code and data as stage 1)

Arms: control and choice_aux (weight 0.5), each with scope top1. A scope is ACCEPTED for the full native recipe only if all hold:
1. choice_aux beats its own scope control: mean paired gain at least 0.03, positive on every seed, bootstrap CI95 excludes zero (same rule as stage 1).
2. Non-inferiority to the full scope: mean accuracy of choice_aux under the scope is not lower than the stage 1 full scope choice_aux result (0.4219, same seeds) by more than 0.03.
3. Held-out response CE not worse than the full scope choice_aux arm (0.0901) by more than 0.02.
If rule 2 or 3 fails, the scope is REJECTED for the full recipe regardless of its speed. A top2 scope is only tested if top1 fails rule 2 or 3 and the other rules hold.
Caveats fixed in advance: the full scope comparison numbers come from GitHub runners and the scope runs from a local CPU (same seeds and data, possibly small numeric differences); the stand-in has random frozen peers; a native confirmation needs separate owner authorization.
