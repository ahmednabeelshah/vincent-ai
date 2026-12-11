# Vincent permanent performance requirements

Apply to all models and CPU/GPU workloads, including future unified neural fusion.

- Use NumPy vectorized calculations, Numba JIT where measured beneficial, PyArrow typed columnar data and bounded parallel workers where applicable; no automatic library installs inside GPU runs, no silent type coercion, and no unbounded workers.
- Prefer batched tokenization, sequence packing, length-aware VRAM-safe GPU batching, batched loss, KV cache, reduced host/device transfer, and lazy microbatch materialization.
- Benchmark with unchanged inputs and numerical/label/document-isolation parity. Optimize wall time and throughput, not just library usage. Retain verified reference paths when acceleration is slower or incompatible.
- Preserve model architecture, validated quality settings, precision, evaluation isolation, signed readiness receipts, checkpoints and optimizer/RNG state. No quality shortcuts.
- Secondary Databricks only for Vincent, A10G-first individual workloads; RTX PRO 6000 primarily fusion, max one GPU, no paid compute. Preserve 90% VRAM guard and do not interrupt existing runs.
- Record versioned implementation, dependency versions, measured CPU/GPU performance and blockers in HANDOFF.md.
