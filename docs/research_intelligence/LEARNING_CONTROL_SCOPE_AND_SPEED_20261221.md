# Cheaper training scope and faster CPU execution (2026-12-21)

Status: pre-registration (commit 10fd2aee, written before any scope result) followed by the measured results below. Verdict: neither top1 nor top2 is accepted; the full scope stays; the lever that works is reduced precision and cached work, which still needs a native quality check.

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

## Native pilot outcome (what actually ran)

The one authorized submission ran and HELD before training. Run 847263692154907 (job 971774479764683) ended after about 70 s with status NATIVE_LEARNING_CONTROL_PILOT_HOLD_LOAD_ValueError. Recorded: 66 source pins verified, actual_model false, optimizer_steps 0, remote_bytes_written 0, checkpoint_writes 0, parent_unchanged true, peak RSS 374,693,888 bytes, elapsed 35.5 s, no quality claim of any kind. The receipt does not name the failing check. The probable cause (inference, not recorded) is the 12 GiB free memory guard that is the first statement of the LOAD stage: the earlier read only diagnostic recorded about 6 GiB available on this host, and the RSS shows the checkpoint restore never ran. Notebook v2 (commit 6f612d60) records memory telemetry so the next run states the cause itself. Authorization for the pilot is consumed.

## Results: cheaper trainable scopes (stand in, digit, trace, 2000 steps, batch 32, 2400 programs, seeds 0 to 2, local CPU, 1 thread per job)

| scope | trainable fp32 | control acc | choice_aux acc | paired gain (per seed) | gain CI95 | choice_aux minus full (0.4219) | response CE (full 0.0901) |
|---|---|---|---|---|---|---|---|
| full (stage 1) | 72.2M | 0.3190 | 0.4219 | +0.1029 | stage 1 | 0 | 0.0901 |
| top2 layers | 577,030 in stand-in | 0.2942 | 0.3802 | +0.0586, +0.0938, +0.1055 (mean +0.0860) | [0.0456, 0.1302] | -0.0417 | 0.1092 (+0.0191) |
| top1 layer | 338,307 in stand-in | 0.2539 | 0.2943 | +0.0313, +0.0351, +0.0547 (mean +0.0404) | [0.0104, 0.0703] | -0.1276 | 0.2777 (+0.1876) |

Pre-registered rule outcome:
* top1: rule 1 holds, rule 2 FAILS (-0.1276 against a margin of -0.03), rule 3 FAILS (+0.1876 against +0.02). REJECTED.
* top2: rule 1 holds, rule 2 FAILS (-0.0417 against a margin of -0.03; all three seeds are lower than the full scope: -0.043, -0.063, -0.020), rule 3 passes narrowly (+0.0191 against +0.02). REJECTED for the full recipe. The repair mechanism still helps under this scope (+0.086), so the mechanism is not scope specific; the scope loses about 10 percent relative accuracy.
* Stand in wall clock per job: top1 1294 to 1443 s, top2 1522 to 1829 s, full scope on GitHub runners 1291 to 1733 s. The stand in loop does not cache the frozen prefix, so a smaller scope saved no time there; the saving only exists with a prefix cache (see below), and it is moot because both scopes are rejected on quality.
* Caveats: full scope numbers come from GitHub runners, scope numbers from a local CPU (same seeds and data); stand in peers are random and frozen; nothing here is native evidence.

## Results: faster CPU execution of the full fp32 recipe (random weight full size fixture, local 4 core AMX CPU, fresh process per memory number)

| variant (batch 4, sequence 192, full 72.2M fp32 scope) | seconds per train step | peak RSS (GiB) |
|---|---|---|
| fp32 baseline | 5.3 to 5.7 | 5.50 |
| fp32 plus exact dequantized weight cache (bitwise identical weights, cache 1.93 GiB) | 4.7 | n/a (adds 1.93 GiB) |
| bf16 autocast (not quality validated) | 1.9 to 2.5 | 4.46 |
| fp32, batch 2 | 3.2 to 3.6 | 5.03 |
| bf16, batch 2 | 1.4 to 1.8 | 3.84 |
| fp32, batch 1 | 2.1 | 4.68 |
| bf16, batch 1 | 1.1 to 1.5 | 3.68 |
| top1 scope, prefix recomputed | 3.4 to 3.6 | n/a |
| top1 scope, exact cached prefix (prefix computed once: 1.32 s) | 1.9 to 2.1 | n/a |

Findings:
1. The exact dequantization cache is a small win (about 12 percent) and costs 1.9 GiB; not worth it on a memory limited host.
2. bf16 autocast is about 2.7x faster and saves about 1 GiB, but its quality effect on the real parent is unmeasured; random weight logit deviation (max abs 0.0097 against std 0.576) says nothing about trained margins. It must not be adopted without a paired native check, and the Databricks CPU may lack AMX or bf16, so no Databricks speed claim is made.
3. Memory is the binding constraint on the free host, not only time. Even at batch 1 the fp32 step peaks at 4.68 GiB locally, which is most likely because autograd keeps the dequantized fp32 copy of the frozen int8 weights (about 2.07 GiB) for the backward pass (inference from sizes, not directly profiled; bf16 saves about 1 GiB, consistent with half size saved weights). Adding the 0.85 GiB offset measured between the Databricks diagnostic and the local forward gives about 6.3 GiB at batch 4 and 5.9 GiB at batch 2 against about 6 GiB available recorded on that host. The pilot as designed (fp32, batch 4, 192 tokens) therefore probably does not fit, and the v2 start guard (7 GiB) would hold again.
4. The step that would fix this is a custom autograd function for the frozen int8 matmuls that re-dequantizes in the backward instead of saving the fp32 copy (costs about 0.43 s per step, saves about 2 GiB), combined with micro batches that accumulate gradients to the same effective batch of 4. This is mathematically equivalent to the current objective and needs no new quality claim; it needs a bitwise or tolerance parity test on the real shapes, a new notebook commit, a new reviewed research CI run and a fresh authorization.

## Decision

* Keep the full 72.2M fp32 scope. No cheaper scope passes the pre-registered rule.
* The cached prefix idea is exact and about 2.7x cheaper per step, but it only applies to a scope that was rejected on quality, so it is parked.
* Next free steps: (a) implement the recompute dequant autograd function and micro batch accumulation with parity tests on GitHub Actions; (b) a v3 notebook with guards sized below the observed 6 GiB; (c) after owner review, one more native submission for the 160 step pilot; (d) a separate bf16 versus fp32 paired quality check on the real parent inside that pilot, not as a replacement.
