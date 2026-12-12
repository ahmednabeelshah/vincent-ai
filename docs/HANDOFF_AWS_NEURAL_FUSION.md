# Vincent AWS neural fusion — 2026-12-12

Owner priority: genuine unified AI, not API routing, composite inference or a group of independently answering models. All 34 AWS registry models are candidates. No trading development or Databricks GPU submission in this phase. Preserve original capabilities; no arbitrary size ceiling; optimize only with measured retention.

## Starting point
API-level retest PASS (16/16 synthetic fields, three-model fusion); indexed reference corpus 10,036,359 tokens; actual GLM-5 input 30,506 tokens; structured continuation 120/120 records; estimated cumulative cost USD 0.08589657. Neither this benchmark nor the AWS registry establishes weight fusion, 10M native context or general superiority.

## Repository foundation
- `vincent/neural_fusion/manifest.json`: all 34 IDs, roles, potential public publisher checkpoint locations, explicit review/download/integration status. Source hints are not verified equivalence to AWS-hosted variants. Six public model pages were located; other hints need identity checks. Writer Palmyra has no asserted source. No immutable revision, license or acquisition is claimed for any model.
- `prepare.py`: explicit plan validation and bounded local safetensors acquisition using pinned HF revision; no remote code execution, no model/API calls, no downloads by default. Actual downloads require reviewed license/identity, storage and owner confirmation. Files are SHA-256 recorded; these hashes are receipts, not proof of model quality.
- `weights.py`: offline reference tensor fusion for independently verified common-lineage compatible checkpoints, positive source contributions, strict shape/dtype/key checks and finite values. This is a small-model primitive, not proof that arbitrary heterogeneous LLMs can be averaged. Reuse existing `vincent/training/merge_lab` methods for compatible family experiments.
- Tests in `tests/test_aws_neural_fusion.py`; no actual 34-model weights installed and no training run.

## Later development gates
1. Audit exact official weights, version, tokenizer, architecture, modalities, licensing and redistribution permissions for every candidate; pin immutable revisions and checksums. Missing or restricted weights remain unresolved, never substituted silently.
2. Acquire approved weight shards into external object storage or a local checkpoint store; commit only manifests/code, not weight binaries. Git LFS also has limits and possible costs. No credentials in Git.
3. Group only proven common-lineage checkpoints; align tokenizers and tensors; use existing merging methods and validate each source's capabilities. Do not average incompatible tensors.
4. Research heterogeneous neural integration: learned hidden-state bridges, architecture alignment, expert/layer grafting, multimodal encoders and one shared trainable decoder/state. A neural graph containing actual integrated weights is the target, not a model API ensemble. Independently evaluate whether to retain components or distill compatible learned capabilities; neither approach guarantees preservation of every source parameter or skill.
5. Develop one tokenizer/position scheme, trainable context extension and retrieval/persistent memory. Native context limits do not add; validate actual native token handling and long-range recall separately.
6. Produce one independently loadable checkpoint and inference runtime; benchmark reasoning, code, text, vision, context, memory, latency, numerical correctness and retention against individual sources and compute-matched controls. Never mark unified model complete before actual weights and held-out results exist.

## Usage (no network)
`python -m vincent.neural_fusion.prepare inventory`
`python -m pytest tests/test_aws_neural_fusion.py -q`

Future approved acquisition plan fields: id, repo, revision (40-hex immutable commit), license_review (documented review), max_bytes (positive integer). Run from a suitable machine with huggingface_hub installed, only after reviewing identity, license, network/storage capacity and all required files:
`python -m vincent.neural_fusion.prepare acquire PLAN.json --store /external/checkpoints --confirm-download`
No GitHub binaries, paid compute, AWS inference, deployment or main merge performed by this foundation.

Sources: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github ; https://docs.aws.amazon.com/bedrock/latest/userguide/import-pre-trained-model.html ; https://huggingface.co/deepseek-ai/DeepSeek-V3.2 ; https://huggingface.co/deepseek-ai/DeepSeek-V3.1 ; https://huggingface.co/openai/gpt-oss-20b ; https://huggingface.co/openai/gpt-oss-120b ; https://huggingface.co/moonshotai/Kimi-K2.5 ; https://huggingface.co/zai-org/GLM-4.7-Flash .
