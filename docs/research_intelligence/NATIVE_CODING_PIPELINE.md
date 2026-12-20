# Native coding intelligence evaluation pipeline

Status: engineering preparation only. No actual 617M checkpoint, private corpus,
sealed acceptance task, external sandbox or independent signer is accessed.

## Existing assets reused

The repository already contains Python code-generation adapters for HumanEval,
MBPP and LiveCodeBench, a Docker-gated SWE-bench adapter, a benchmark registry,
a run/resume engine, pass@k and confidence metrics, and synthetic fixtures.
Those modules remain the benchmark-specific parsing and execution layer. This
addition does not regenerate or rerun their completed synthetic experiments.

## Campaign contract

The native coding campaign module pins:
- source commit, parent/candidate checkpoints, tokenizer, dataset manifest,
  contamination report and isolated runner image;
- task inventory, language, task type, split and source digest, without putting
  prompts or private test content in the manifest;
- train, development, acceptance and retention splits;
- matched compute budget and rights, provenance, privacy, deduplication,
  contamination, custody, trust, evaluator, sandbox, owner and free-CPU gates.

Core acceptance coverage is required for Python, JavaScript, TypeScript and SQL.
Java, Go, Rust, C++ and C# are additional supported language identifiers.
The module does not execute generated code. It accepts receipts only from an
externally operated disposable, network-isolated language sandbox and an
independent evaluator. The receipt contract distinguishes native forward passes
from tool calls, delegated model calls and agent orchestration.

## Scorecard

For paired baseline/candidate receipts it reports functional correctness,
pass@1 and pass@k, algorithmic/mathematical/logical reasoning accuracy,
failure-feedback repair success, language/task-type breakdown, retention
regressions, critical security findings, CPU time, tokens, peak memory and
matched-compute status. Each receipt binds a pinned campaign, checkpoint, task,
seed, attempt, runner, evaluator and independent signature.

The scorecard always emits promotion_allowed=false and
scientific_improvement_claim_allowed=false. Missing admission or unverified
external receipts leave the campaign on HOLD.

## Actual-model gate

All 29 native dataset records remain quarantined. The actual parent checkpoint
and protected private storage are not accessible to public GitHub Actions.
Workspace standing policy/ACL and owner trust roots remain external gates.
Consequently the campaign is a prepared protocol, not an executable training
pipeline or a measurement of Vincent coding capability. Synthetic unit-test
receipts exercise only schema, metric and fail-closed behavior; they are not
scientific results.


## Repository implementation

- `experiments/vincent_unified/native_coding_eval.py` builds content-addressed
  task manifests without prompts or private tests, requires disjoint
  train/development/acceptance/retention inventories, and pins source,
  parent/candidate checkpoints, tokenizer, dataset manifest, contamination
  report, runner image, evaluator and at least three independent seeds.
- Campaign admission is a separate owner/governance signature over the exact
  canonical manifest. Dataset, custody, trust-root, owner, CPU, sandbox and
  source-review flags alone cannot authorize receipt review.
- The scorecard requires independently verified paired baseline/candidate
  receipts for every acceptance/retention task and seed. Receipts bind native
  checkpoint, code/data task digests, runner, evaluator and measured resource
  use. Tool calls, delegated model calls and agent orchestration are excluded
  from native forward-pass evidence.
- The paired scorecard reports language and task-type breakdowns for
  functional correctness, reasoning accuracy, repair success, pass@k, CPU,
  generated tokens and peak memory. It checks matched CPU/token budgets,
  retention regressions and critical security findings. It never authorizes
  execution, promotion or an improvement claim.
- `tests/test_native_coding_eval.py` uses synthetic signed stand-ins only.
  It validates schema, digest binding, missing admission, missing/invalid
  signatures, duplicate or unpaired receipts, delegation rejection,
  resource-budget mismatch, retention and security holds. It is not model
  evaluation evidence.

Native coding CI and autonomous growth CI use free CPU-only GitHub runners.
The real code-execution evaluator is deliberately external and must be a
disposable network-isolated sandbox. Existing Python rlimit verification does
not block network sockets and is not acceptable as the only security boundary.


## Benchmark receipt admission hardening

The benchmark-facing receipt module at vincent/benchmarks/native_coding.py is a separate evaluation/metrics layer from the campaign-level contract at experiments/vincent_unified/native_coding_eval.py. Its manifest builder now always emits PREPARED_HOLD and execution_allowed=false, irrespective of boolean admission flags. authorize_campaign_manifest is the only transition to PREPARED: it verifies an external signature over the prepared manifest digest and the complete admission map. verify_campaign_manifest and score_campaign_receipts require the external verifier again before trusting an authorized manifest. Receipts require at least three distinct paired seeds per task and arm; CPU, prompt-token and completion-token budgets are matched; retention regression or any critical security finding forces HOLD. Even REVIEW_ONLY never permits promotion or a scientific improvement claim.

The synthetic tests in tests/test_v31_coding_pipeline.py validate the signing boundary, no-self-authorization, signer re-verification, distinct seed replication, paired receipts, failure-feedback repair, tool/delegation exclusion, expiry, retention and security holds. No production Ed25519 root is provisioned by these tests.
