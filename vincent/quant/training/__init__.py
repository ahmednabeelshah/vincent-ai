"""Quality-controlled training for the owner-validated A10G full Qwen3-32B rank-64 disk-offload architecture.

  a10g_offload_spec  locked spec of the V5 architecture + validator that refuses deviations
  data               chat JSONL, assistant-only encoding, disjoint splits + test-access guard, curriculum
  quality            V5 diagnosis, LR schedule / grid / range test, early stopping, selection log, small-data guard
  adapter_store      atomic sharded safetensors adapter (+ optional optimizer) checkpoints with manifest, retention
  long_context       1024 -> 2048 -> 4096 validation plan, memory ESTIMATES, long-input packing harness
  manifest           reproducible run manifest and `python -m vincent.quant.training plan`

CPU-tested with tiny random-init Qwen3 + peft. Nothing here downloads weights, uses a GPU or calls Databricks; the V5
offload implementation itself is not in this repository.
"""
