# Vincent AWS unified intelligence — isolated initial implementation

User-reported successful inference in us-east-1: 34 models. All are registered; denied, incompatible, and untested models are excluded. AWS-only, no change to the prior trading, GPU, API or frontend implementation. No model weights are fused. Capability assignments are provisional priors, not measured benchmark scores. Vision models are currently text-only through this transport; multimodal ingestion and tool execution are not implemented. No inference was run during development.

## Context and quota policy
Official model cards verify seven native context/output pairs (registry); remaining native limits are null rather than fabricated. Local working caps are deliberately smaller (unknown native: 8192/1024; known native: max 64000/4096). Byte estimate over-reserves in typical text, but isn't an exact tokenizer. The complete stage outputs, task instructions and current prefix persist in SQLite. A length finish switches to another eligible model on the next segment. If all models cannot fit the exact handoff, block instead of silently losing context. Longer source ingestion requires explicitly chunked stages; full retrieval/summarization, file parsing and document rendering are not yet implemented. Separate model quotas are not literal combined context or guaranteed additive capacity. Account-level limits and AWS enforcement always apply.

Sources:
- https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-mantle.html
- https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html
- https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html
- https://aws.amazon.com/bedrock/pricing/

## Local operation (Python 3.10+, stdlib only)
Git checkout dev/aws-unified-intelligence, run from repository root:
`python -m vincent.aws_unified.cli models`
`python -m vincent.aws_unified.cli template` produces an intentionally invalid budget template; store it at ~/.vincent_aws_budget.json and edit with current official USD/million rates for enabled models, remove unpriced entries, set a small cumulative estimated budget and token cap. Optional input_tpm/output_tpm fields can be filled from actual Service Quotas. No prices or actual account quotas invented. Confirm credit eligibility and set AWS billing alerts independently. Local estimated budget is not an AWS billing hard cap: estimates, external usage, caches and actual provider charges can differ. Keep one local task runner; SQLite reservations protect cumulative estimated accounting across processes but concurrent task resumes are not supported. No automatic retries after ambiguous responses, and persisted in-flight tasks fail closed. Never delete the ledger to resume an uncertain call.
`python -m vincent.aws_unified.cli create path/to/plan.json`
`python -m vincent.aws_unified.cli run TASK_ID --confirm-credit-use`
`python -m vincent.aws_unified.cli show TASK_ID`
`python -m vincent.aws_unified.cli usage`
Set AWS_BEARER_TOKEN_BEDROCK only in your local environment, never commit it or share it in chat. A single bounded request per segment, no background work.

Example plan:
{"goal":"Write a concise report","steps":[{"role":"read","instruction":"Extract facts from the source pasted here."},{"role":"write","instruction":"Draft from extracted facts."},{"role":"review","instruction":"Check the draft against extracted facts, identify unsupported claims."}]}

## Handoff
Initial local orchestration and mocked CPU tests only. Pending: per-model price/actual quota verification, live tests with owner-held key, independent skill benchmarks, richer context retrieval and document tools, application integration and deployment. Existing main remains unchanged.
