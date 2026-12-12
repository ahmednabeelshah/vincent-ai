# Vincent Fusion: Hugging Face-first acquisition

Decision (2026-12-13): supersede bulk laptop/Drive source-model mirroring with on-demand acquisition from Hugging Face. Preserve the existing frontier-first inventory (21 models, seven datasets; aggregate parameter estimate ~14.373T, not a final architecture size).

- Pin source revisions, verify licenses, access, shard sizes and integrity. Acquire only required files using resumable CPU-side downloads.
- Verify zero-cost compute, storage capacity, network access and CPU/GPU shared storage before execution. No paid fallback.
- Use Databricks GPU for bounded incremental fusion, training and distillation only after preflight. Validate architecture/tokenizer alignment, offloading and quantization; do not assume full-model fit or successful heterogeneous fusion.
- Preserve existing GPU evaluation and checkpoints; do not restart completed work or interfere with active runs.
- Store unique Vincent checkpoints, final weights, configuration, tokenizer and evaluation artifacts in durable storage (Google Drive or Hugging Face subject to capacity and licenses). Export offline-capable final model when validated.
- Laptop bulk download stopped; source mirror deleted from Drive by user. No redundant source mirroring by default.
- GitHub remains source of truth; update HANDOFF.md during implementation. This document records the plan, not proof of implementation or execution.

## Implementation update — 2026-12-13

- Cloud-only execution planner and bounded inference smoke-test helper added in 3f1e094; tests a0a3df6; dedicated CPU CI fd8f43a, Actions run 49013570697 SUCCESS. All 21 frontier models remain in original priority order. Runtime evidence required before inference; direct fusion candidates require same lineage, tensor and tokenizer compatibility, and reviewed license. Heterogeneous models are distillation candidates, not proven fused models.
- Prepared Databricks runtime diagnostics notebook 33_neural_fusion_runtime_probe.py (424c5f0). No new job submitted; runtime egress, storage quota, shared mounts and zero-cost coverage are still unverified. Live MCP preflight deployment 3c98622c-42f5-476a-9216-6949df209ffd previously verified GLM-5 metadata and existing workspace volume visibility; additional workspace directory returned 404. No laptop mirroring or source weight export.
- Latest actual evaluation status: run 796271048415010 TERMINATED/SUCCESS at job level, report verdict FAIL, UnicodeDecodeError, 121.1 minutes, 480 entries each in candidate/base replies/losses reported. This is not a quality success; reconcile prior checkpoint and response inventory before any resume, do not infer missing data or restart training. No active run in sampled inventory. Additional workspace execution remains disabled. No new compute or weights launched; no paid fallback.
