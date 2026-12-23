# Next-generation research cycle: pre-registration (2026-12-23)

Code: vincent/learning_control/nextgen.py. Scheduler: .github/workflows/vincent-nextgen-research.yml on main. State: branch research/vincent-nextgen-state, research_state/nextgen.json. Compute: free public GitHub CPU only. Testbed: the stand-in. No private weights, no checkpoint, no Databricks, no GPU. No result is a claim about the 617M native model and none authorizes native training.

## Hypotheses (new; gap rounds A and B are consumed)

| order | experiment | arms (matched null) | protocol, seeds | runs when |
|---|---|---|---|---|
| 1 | cdr-native160 | cdr (cdr_null) | native160, 0 to 4 | first |
| 2 | cd-native160 | cd (cd_null) | native160, 0 to 4 | cdr-native160 decided |
| 3 | cdr-long | cdr (cdr_null) | long, 0 to 2 | cdr-native160 SUPPORTED |
| 4 | cd-long | cd (cd_null) | long, 0 to 2 | cd-native160 SUPPORTED |

cd weights number copy and number derived tokens 3.0. cdr adds true response rehearsal at one example per four (mirrors the native cdr arm). Each null shuffles the same weight multiset over the response positions; cdr_null also swaps the rehearsal responses. The control arm is not rerun: the committed gap round B records are reused, and every unit must reproduce the control's step 0 measurements exactly (tolerance 0.002) or the cycle holds.

## Decision rule (same bar as gap round B, target content_acc, paired by seed)

SUPPORTED iff mean gain over control at least 0.03, positive on 4 of 5 seeds (3 of 3 long), mean margin over the null at least 0.015, positive on 4 of 5 (2 of 3 long), template accuracy not more than 0.03 below control (0.01 long), content_exact not more than 0.01 below, retention CE not more than 0.10 above (native160). Verdicts are final; no unit is rerun; when nothing is eligible the cycle is idle (registry_exhausted). New hypotheses need a new pre-registration.

Disclosure: one local smoke run of cdr seed 0 (native160) was made before this file was committed, to check the matched start. The rule is the unchanged round B rule.

## Follow-up pre-registration (2026-12-23, written after the first two verdicts)

Seen before writing this: cdr-native160 NOT_SUPPORTED (content_acc -0.030, template -0.165); cd-native160 NOT_SUPPORTED with content_acc +0.053 over control, +0.074 over its null, and only the template guard failed (-0.053 against a limit of -0.03).

| order | experiment | arms (matched null) | protocol, seeds | runs when |
|---|---|---|---|---|
| 5 | cd2-native160 | cd2 (cd2_null) | native160, 0 to 4 | cd-native160 decided |
| 6 | cd2-long | cd2 (cd2_null) | long, 0 to 2 | cd2-native160 SUPPORTED |

Hypothesis: the template loss is a dose effect, so weight 2.0 instead of 3.0 keeps a content_acc gain of at least 0.03 while template accuracy stays within the guard. Same decision rule, unchanged. Limitation: the dose was chosen after seeing results on the same five seeds and control records, so a SUPPORTED verdict is exploratory and needs confirmation on new seeds before any use.

