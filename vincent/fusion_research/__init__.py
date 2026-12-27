"""Vincent AI parallel research & engineering package (dev/gemini-fusion-research).

Covers all five independent workstreams without modifying main, Rupaiyya,
or the active production backend:
1. Advanced neural fusion (quant_adapters, compression_dedup, progressive_fusion)
2. Complete 29-dataset preparation (dataset_pipeline)
3. Unified training methodology (unified_training)
4. Independent contamination-resistant evaluation (eval_suite)
5. Inference optimization & production readiness (inference_runtime)
"""

__all__ = [
    "quant_adapters",
    "compression_dedup",
    "progressive_fusion",
    "dataset_pipeline",
    "unified_training",
    "eval_suite",
    "inference_runtime",
    "run_research_suite",
]
