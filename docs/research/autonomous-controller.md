# Vincent research controller

This controller coordinates public repository engineering for Vincent A, B, C and
Round 8. It does not train private weights, invent research code, or submit
Databricks jobs from public Actions. Existing branch push workflows perform
bounded engineering tests. The scheduled scan checks their evidence every five
minutes (offset two minutes from the hour), subject to GitHub scheduling and
fair-use limits. It never re-runs unchanged heavy tests.

## Activation
The scheduled workflow must be on the repository default branch. A push to the
controller research branch runs the public contract tests and a read-only live
scan, but does not activate cron. Merge only the reviewed controller PR; keep
`git.deploymentEnabled=false` and leave application code, private credentials,
active notebooks, and checkpoint custody unchanged.

[Milestone queue, issue #8](https://github.com/ahmednabeelshah/vincent-ai/issues/8)
is a machine-managed status snapshot; it changes only when the evidence changes.
Closing it pauses issue publication. Disable the Actions workflow to stop checks
entirely.

## Major-milestone contract
When a research agent finishes a substantively new actual-model experiment
design (or a new validated engineering repair, inventory, or composition
experiment), it commits a declaration at
`.github/vincent-major-milestones.json` on its own branch. It must point to the
**immutable earlier reviewed notebook source commit**, not a later documentation
commit. There may be at most four declarations per branch. The bootstrap config
contains the already reviewed B process-isolation repair. A branch declaration,
including an empty list, replaces bootstrap entries for that branch.

```json
{
  "schema": 1,
  "milestones": [{
    "id": "b-process-isolated-parity",
    "track": "B",
    "kind": "full-network-parity",
    "source_sha": "c6ab406aad3f1a3a02a78cff2e633c464e0eaecc",
    "notebook": "notebooks/research/cpu_vincent_b_isolated.py",
    "notebook_sha256": "a23ecf1079a21a7428f26056ec90239f327e9288fa7ea1802a6b851aa0556e32",
    "review_run": 50034636312,
    "contract_run": 50034636647,
    "contract_workflow": ".github/workflows/vincent-b-isolated.yml",
    "predecessor_run": 619754456206841
  }]
}
```

Other allowed kinds: learning, source-inventory, inference-parity, composition,
checkpoint-recovery. Track must match the configured branch. C's designated
research branch is `research/vincent-c-complete-models`; until it exists,
C is reported as not initialized. Never claim a milestone for minor changes or
repeat an already reconciled experiment.

Public checks: branch ancestry, exact notebook SHA-256 and Databricks source
header, owner commit review trailer, successful distinct source-review and
contract workflows on the exact source SHA and branch, owner push actor, and
duplicate notebook detection. No private information is needed.

## Authenticated coordinator (Databricks only at major milestones)
A row labeled PUBLIC_EVIDENCE_PASSED is a **candidate**, never execution
authorization. A separate authenticated Vincent MCP coordinator must:
1. Read latest main AGENTS.md and branch HANDOFF.md. Reconcile predecessor,
   current run registry, pending submissions, scientific purpose and lineage.
2. Confirm the major milestone is actually new and sufficient. Verify exact
   CI/contract evidence and source review through the authorized MCP
   `review_file` interface with existing required dependency parameters.
   Match the authoritative review digest; the notebook hash is not that digest.
3. Confirm free CPU, workspace, time and storage budgets, authenticated
   scope, private custody, and any real concurrency or exclusive-writer
   constraints. Do not overlap incompatible jobs. Never put private
   credentials or weights in public Actions.
4. Call `prepare` through the existing `research-cpu-v1` route. Only if READY
   and all genuine gates pass, call `submit` once with the exact existing
   digest-bound request id. If submission is ambiguous, reconcile, do not retry
   blindly. No new credentials or bypass.
5. Record the sanitized receipt and run id in the research branch and
   HANDOFF.md. Retire the declaration by replacing it with the next
   scientifically justified milestone or an empty list. Monitor until
   terminal and preserve the application verdict independently from provider
   status.

The existing scheduled research agents can consume the queue during their
authorized sessions; a five-minute public check is not a five-minute AI
coding or private-execution session. If the authenticated coordinator is not
available, the queue remains pending. The public runner cannot mint an MCP
grant or autonomously submit private runs.

## Evidence and constraints
No claim of continuous 24/7 compute, new model quality, or automatic private
execution follows from installing the scheduler. GitHub may delay scheduled
runs. Use standard public CPU runners for bounded repository tests only; stop
or reduce cadence if provider limits require it. Keep A/B/C distinct until
independent quality and parity support mutual transfer.
