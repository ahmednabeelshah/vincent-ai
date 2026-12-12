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

## Phase 1 extended context
Context index and resumable multi-model workflows added in `context_index.py`, `extended.py`, and `context_cli.py`. All original UTF-8 text retained with SHA-256 and offsets; scope isolation and snapshot ceilings; exact reconstruction; SQLite FTS5 lexical retrieval (not semantic retrieval). Source file limit 128 MB, not a token claim. Context work shares the existing model registry, token and estimated credit ledger. Fusion uses a reasoner, different reviewer and different writer. Scan iterates all source chunks then performs bounded three-way hierarchical reduction, with intermediate nodes and provenance persisted. Scanning every chunk does not establish lossless model comprehension. It can require thousands of billable calls; use targeted retrieval when appropriate. Model outputs are checked for completion and size, no automatic resubmission after ambiguous calls. Final output is bounded to 1024 tokens; existing original engine supports segment continuation separately. No weight merging or deployed web UI changes.

Usage from repository root:
`python -m vincent.aws_unified.context_cli ingest project source.txt`
`python -m vincent.aws_unified.context_cli inventory project`
`python -m vincent.aws_unified.context_cli search project "question"`
`python -m vincent.aws_unified.context_cli create project "question" --mode fusion`
`python -m vincent.aws_unified.context_cli run TASK --steps 3 --confirm-credit-use`
`python -m vincent.aws_unified.context_cli show TASK`
`python -m vincent.aws_unified.context_cli node TASK LEVEL ORDINAL`
Use --mode scan for exhaustive analysis; resume with bounded run calls. Requires SQLite FTS5. Keep source database private (plaintext), select data authorized for AWS processing. Existing budget config requires verified prices for participating models. No API calls during ingest, inventory or search. Synthetic million-whitespace-word storage/retrieval test is not a million-native-token end-to-end model benchmark. Mocked fusion and scan tests do not establish live model accuracy. Pending: actual price/quota discovery and owner-key live long-context tests; semantic retrieval, PDF/DOCX ingestion, adaptive long-output handoff, production integration and neural fusion.

## Live validation suite
`python -m vincent.aws_unified.live_benchmark --run-dir PATH --confirm-credit-use` runs only with owner-held local AWS_BEARER_TOKEN_BEDROCK. Six expected calls: three distinct fusion models, two resumed task stages, one direct GLM-5 long prompt. Synthetic corpus >1M whitespace words, exact retrieval/reconstruction, exact value and sum scoring, model identities, actual usage if supplied. Standard published US East rates from https://aws.amazon.com/bedrock/pricing/ (GLM-5 $1/$3.20, DeepSeek V3.2 $0.62/$1.85, Kimi K2.5 $0.60/$3, GLM 4.7 Flash $0.07/$0.40 per million input/output). Review current rates and credit eligibility before running. Local $0.25 estimated and 150k-token cap, not a guaranteed AWS bill ceiling. Fresh run directory required; do not blindly retry ambiguous calls. API calls are owner-run only. Report in vincent_live_context_report.json, no credentials. Mocked suite test not a live result. Intermediate/final output ceilings in extended workflow increased to 2048/4096 to permit reasoning tokens; intermediate visible text remains bounded. True weight fusion remains gated on live evidence.

## Advanced validation (all remaining gates)
Prior user-provided live v1 report PASS: 1,000,017 whitespace words, 3-model collaboration, six calls, 8,211 actual tokens, estimated $0.00879421; direct GLM-5 input 3,625 tokens. Not proof of million-token native context. Advanced suite: `python -m pip install tiktoken==0.12.0`, then `python -m vincent.aws_unified.advanced_benchmark --run-dir PATH --confirm-credit-use`. Owner local API key only. One fresh run directory; no blind retry after uncertain calls. Offline mode `--offline` counts reference tokens and verifies storage and exact recall without AWS. Counts actual o200k_base reference tokens summed over independently encoded documents; this is not the AWS model tokenizer or native context. Four matched synthetic document questions, four source documents per case spread throughout the corpus, revisions and draft distractors, strict JSON scoring; three individual baselines versus actual three-stage fusion, same initial evidence, token/cost reporting. A direct long prompt requires at least 10,000 provider-reported input tokens and exact answers. Live output cutoff benchmark forces one inexpensive Mistral model to hit its output cap, checks exact record prefix, switches to another model and requires exact complete nonduplicated result. This proves structured continuation only, not arbitrary prose. Local estimated ceiling $0.50 / 400k tokens, standard US East rates (Ministral 8B $0.15/$0.15, 14B $0.20/$0.20 per million input/output). Confirm AWS credit coverage; local ledger cannot guarantee account bill. No GPU, no neural weights, no production changes. Small synthetic comparison cannot prove universal superiority. Report stores raw synthetic outputs and provenance. Live tests remain owner-run.
