# Integrating the next CPU notebook

See the [actual V9B rehearsal](actual-a.md) and [Round 7 integration scope](round7-integration.md). The completed private study is immutable at 15676d9. Its one-time authority does not carry to the newer source.

Round 8 is an isolated research branch. No active notebook, deployed runner or prior review digest changes. Normal ChatGPT High owns the scientific protocol. No private Round 8 execution is authorized by this guide.

## Before a private job

1. Reconcile the live registries and Round 7 owner. The earlier native recovery 683967774685216 passed. Never resubmit it. Wait for any active private training to finish. Confirm the Free Edition CPU workspace, no paid fallback, exclusive writer, approved storage and transfer budget, and existing ACLs. Keep the checkpoint publication grant distinct from disposable compute.
2. Pin an exact commit with the new entry, a reviewed dependency closure, the notebook SHA-256 and the Vincent-Review trailer. Require the reviewed research gate and checked-out CPU regressions on that commit. Follow the existing [research-cpu-v1 review sequence](../round6/execution.md) with a new scientifically justified request only. None of the public receipts here are a private notebook review.
3. Retain the notebook's original private source and parent inventory verification, split firewall, deny lists, sealed panels, grading, generation limit, prompt order, batch size, seed, optimizer settings and deadline. The notebook wrapper supports the Round 4/5 single-row FP32 control with LR 1e-5. Do not silently substitute it for Round 6 replay, another learning objective, or a different optimizer schedule.
4. After the pinned CPU environment is installed and the notebook interpreter restarted, call bootstrap before importing Torch or Numba. The supported private package versions are in notebook.py. A reviewed immutable environment may supply these dependencies if the version checks pass. The bootstrap never installs packages or requests compute.

```python
from experiments.v9b_round8.notebook import bootstrap, execute
host = bootstrap()
# Retain the original notebook's verified model and data loading here.
# Only an admitted student copy is trainable. Never pass the immutable parent.
```

## Training with native DurableJournal

Use the [native adapter and pinned protocol](continuation.md#native-checkpoint-compatibility) for a separately authorized native writer. This is a separate storage choice. A legacy training schedule must retain its own journal reader and trainer. Do not combine the native adapter with the Lineage mirror.

## Training with Round 6 Lineage

Use the verified parent SHA and a config that binds the code, tokenizer, objective, complete ordered rows, seed and schedule. Bind the same configuration and initial parent on restore. Always use a leased, dedicated directory under the existing Round 6 root. The example assumes the notebook already produced the named inputs through approved verification. The lease must be independently verified and remain active throughout.

```python
from experiments.v9b_round6.lineage import Lineage

with Lineage(path, parent_sha, config, lease=verify_lease) as journal:
    out = execute(student, tokenizer, rows=ordered_training_rows,
                  journal=journal, expected=trusted_head, guard=deadline,
                  tuning=approved_tuning, save_interval=interval)
    next_pin = out["checkpoint"]["sha256"]
```

Use the immutable parent hash as the initial trusted head. Pin each committed head independently. Supply the complete ordered training prefix on continuation. An already completed prefix, missing pin, fork or reordered history fails. A failed update poisons the session. Discard it and restore a fresh student. Budget at most 10 Lineage generations and 10 GiB total, including abandoned objects. Choose the interval to fit both bounds and leave room for interruption. The default is one final save. Only complete optimizer boundaries are resumable.

The optional tuning dictionary requires a disposable factory returning a fresh model and three fixed training-only rows, a workload SHA-256, exact source commit, intended horizon and a caller-owned trusted cache. Include parent identity, topology, shapes, objective, environment and schedule in the workload hash. Calibration itself performs updates and needs separate private authorization. Never substitute live rows, the active student or a held-out panel. A previously verified matching profile avoids recalibration. Without such admission pass tuning=None. For an explicitly validated memory configuration use cache_bytes instead, in bytes. The live budget may reduce it or disable it. A default exact plan with no profile uses native math and no additional weight cache.

## Evaluation

```python
result = execute(frozen_model, tokenizer, tasks=complete_tasks,
                 guard=deadline, batch_size=protocol_batch,
                 max_new_tokens=protocol_limit, certificate=trusted_certificate)
```

The first evaluation of an unknown panel uses the reference and returns a certificate in result["score"]["certificate"]. Preserve it privately under the exact reviewed code and environment. With compare=True the same call also checks the incremental decoder against the reference. The digest includes every generated ID and decoded text, including stops. On mismatch the reference wins. The result uses the original numerical parser. Keep the original protocol's additional per-family, single-row and acceptance checks. Never publish task content, answer arrays or private hashes to public CI. Only release sanctioned aggregate fields from result["receipt"].

## Remote custody

Native Journal retains its existing DurableJournal and GitHubStore. The Round 6 format uses LineageStore, separate r6-v1 tags and original format-1 manifests. No conversion by relabeling is supported. To migrate an existing format-1 chain bind its original parent, optimizer, config and trusted head with Lineage.restore first. Then call remote.sync(log, expected=pin) under the newly admitted writer lease. The private constructor takes the Lineage binding, pinned source, original GitHubStore admission evidence and owner-approved secret reader. Logs must never include credentials.

For the optional training mirror, first bind a verified log to establish its binding, then use a fresh student and fresh optimizer for execute. Enter Mirror(remote, journal) inside the lease and pass mirror to execute. Only enable async_io with an explicitly thread-safe lease and independent transfer budget. It reads committed files, never live tensors. Join before another save or leaving the lease. A failure can leave an unpublished draft and a newer committed local checkpoint. Reconcile it by exact ID. Never overwrite assets or roll back to an older release.

For restore bind an empty leased destination with a verified original parent via Lineage.restore at the parent pin. Use remote.recover(destination, expected=trusted_head), then restore the verified head into a fresh student and optimizer before training. Quarantine a partial destination on error. On successful transfer verify progress, counters and the next matched update independently. A private end-to-end test of this specific transport remains outstanding.

For separate evaluation calibration use evaluation_tuning only on an evaluation-only call. Pass a dictionary with source, cache, horizon and calibration, a list of up to twelve independently admitted training prompts with split set to train. The selector compares whole native and incremental sequences, accounts for setup and rejects slower or mismatched plans. It does not create a certificate for a different panel. Never use protected evaluation inputs for calibration. Set the requested protocol batch size and generation limit on execute itself.

## First evaluation and Round 7 coordination

The separate coordinator run 765526953727288 ended at parent qualification with 10 correct of 90 and zero optimizer steps. Qualification used 1,086.96 of 1,203.49 application seconds. Do not repeat that panel to populate a cache. For the next distinct protocol, a native first pass may reuse immutable dequantized matrices without reusing past answers. Keep the exact parent loader, deadline, prompts, grading and scientific gates. The benchmark's 2 GiB cache allocation is a ceiling for public testing, never a guarantee of space on Free Edition.

Example for a separately authorized workload whose cache cap has been approved and whose immutable weights have been verified

```python
first = execute(frozen_model, tokenizer, tasks=complete_tasks,
                guard=deadline, batch_size=protocol_batch,
                max_new_tokens=protocol_limit, cache_bytes=admitted_bytes)
```

No certificate is supplied on this path. Check receipt.generations for reference and receipt.weights for cached_bytes and hits. A model created entirely inside inference_mode can lack mutation counters. Such tensors fall back to native retrieval. Preserve every relevant native step in a new application review. No automatic change to existing reviewed jobs is made here.

## Paired comparison before adoption

The [comparison harness](../../../experiments/v9b_round8/validation.py) is a research function, with no run submission, private loader, release or automatic selection. Follow the private preflight above and use a new separately reviewed source. An approved factory must verify the original parent and return a disposable trainable copy and the verified tokenizer on each call. Use a complete authorized development panel and a bounded prefix of one to eight approved training rows. Use the same control objective, seed, original generation settings and deadlines. A training comparison requires specific training authorization even when its copies will be discarded.

```python
from experiments.v9b_round8.validation import compare

result = compare(verified_disposable_factory, training_prefix, approved_panel,
                 guard=deadline, study="stream", batch_size=protocol_batch,
                 max_new_tokens=protocol_limit)
```

For the independent cache study pass study="cache" and an approved positive cache_bytes ceiling. Only one experiment runs per call. The function compares a fresh reference with a fresh candidate and resets the caller's RNG state. Require active and matched, no mismatches and every comparison true. Inspect cached_bytes for actual admission. It measures audited training and evaluation. Final throughput measurement requires a separate matched workload without the audit overhead. Do not promote on the basis of a successful diagnostic. No checkpoint publication is part of this comparison.
