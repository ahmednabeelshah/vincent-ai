# Vincent Fusion: Hugging Face-first acquisition

Decision (2026-12-13): supersede bulk laptop/Drive source-model mirroring with on-demand acquisition from Hugging Face. Preserve the existing frontier-first inventory (21 models, seven datasets; aggregate parameter estimate ~14.373T, not a final architecture size).

- Pin source revisions, verify licenses, access, shard sizes and integrity. Acquire only required files using resumable CPU-side downloads.
- Verify zero-cost compute, storage capacity, network access and CPU/GPU shared storage before execution. No paid fallback.
- Use Databricks GPU for bounded incremental fusion, training and distillation only after preflight. Validate architecture/tokenizer alignment, offloading and quantization; do not assume full-model fit or successful heterogeneous fusion.
- Preserve existing GPU evaluation and checkpoints; do not restart completed work or interfere with active runs.
- Store unique Vincent checkpoints, final weights, configuration, tokenizer and evaluation artifacts in durable storage (Google Drive or Hugging Face subject to capacity and licenses). Export offline-capable final model when validated.
- Laptop bulk download stopped; source mirror deleted from Drive by user. No redundant source mirroring by default.
- GitHub remains source of truth; update HANDOFF.md during implementation. This document records the plan, not proof of implementation or execution.
