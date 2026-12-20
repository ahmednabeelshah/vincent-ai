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
