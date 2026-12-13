"""Unified Vincent performance gate. Measures, never assumes, speed or quality.

A short representative pilot must precede full training. Configuration selection
cannot silently change training tokens, loss masks, optimizer semantics or quality
criteria. Estimates are conditional projections, not runtime guarantees.
"""
import math
from .fusion_optimization import work_key

# Every performance experiment binds its actual values to the receipt identity.
PARAMETERS={
 "source_and_data":("model_digest","dataset_digest","split_digest","tokenizer_digest","template_digest","packing_policy","loss_mask_digest","sequence_length_distribution","tokenization_cache_digest","shuffle_seed"),
 "training_semantics":("trainable_parameter_digest","precision_policy","optimizer","optimizer_state_precision","learning_rate_schedule","effective_batch_tokens","gradient_accumulation","gradient_clipping","objective_digest","training_token_budget","rng_policy"),
 "compute":("gpu_type","gpu_count","vram_bytes","host_ram_bytes","cpu_cores","interconnect","runtime_versions","attention_backend","kernel_backend","compile_policy","quantization_policy","activation_checkpointing","offload_policy","distributed_strategy","microbatch_size","sequence_buckets"),
 "data_pipeline":("workers","worker_threads","prefetch_depth","pin_memory","persistent_workers","mmap_policy","arrow_backend","numba_policy","simd_blas_policy","io_concurrency","chunk_bytes","cache_policy"),
 "durability_and_validation":("checkpoint_interval_steps","checkpoint_format","checkpoint_write_policy","checkpoint_target","resume_state_digest","evaluation_interval_steps","evaluation_token_budget","generation_batch_size","max_new_tokens","validation_protocol_digest","acceptance_thresholds_digest"),
}
METRICS=("startup_seconds","train_seconds","training_tokens","optimizer_steps","input_wait_seconds","checkpoint_seconds","checkpoint_count","evaluation_seconds","evaluation_count","peak_vram_bytes","peak_host_ram_bytes","gpu_utilization","padding_fraction","loss","gradient_norm")
# These settings may alter output; do not compare different values as a
# quality-equivalent speed optimization without an independent paired study.
QUALITY_KEYS=("model_digest","dataset_digest","split_digest","tokenizer_digest","template_digest","loss_mask_digest","shuffle_seed","trainable_parameter_digest","precision_policy","optimizer","optimizer_state_precision","learning_rate_schedule","effective_batch_tokens","gradient_clipping","objective_digest","training_token_budget","rng_policy","validation_protocol_digest","acceptance_thresholds_digest","evaluation_token_budget","max_new_tokens")

def identity(config):
    missing=[k for keys in PARAMETERS.values() for k in keys if k not in config or config[k] is None]
    if missing:raise ValueError("Incomplete performance configuration: "+",".join(missing))
    return work_key(stage="unified_training_performance",inputs={k:config[k] for k in QUALITY_KEYS},settings=config)

def number(m,k,*,positive=False):
    x=m.get(k)
    if type(x) not in (int,float) or not math.isfinite(x) or x<0 or (positive and x<=0):raise ValueError("Invalid measurement: "+k)
    return x

def assess(config,m,*,minimum_steps=20,minimum_tokens=4096,minimum_vram_headroom=0.10,minimum_ram_headroom=0.10):
    key=identity(config)
    if m.get("config_key")!=key:raise ValueError("Measurement identity mismatch")
    for k in METRICS:
        if k=="loss":
            if type(m.get(k)) not in (int,float) or not math.isfinite(m[k]):raise ValueError("Invalid loss")
        else:number(m,k,positive=k in ("train_seconds","training_tokens","optimizer_steps"))
    if m["gpu_utilization"]>1 or m["padding_fraction"]>1 or m["input_wait_seconds"]>m["train_seconds"]:raise ValueError("Invalid fractions or timing")
    if not 0<=minimum_vram_headroom<1 or not 0<=minimum_ram_headroom<1:raise ValueError("Invalid headroom")
    holds=[]
    if m.get("representative_sequence_mix_verified") is not True:holds.append("UNREPRESENTATIVE_BATCHES")
    if m.get("warmup_excluded") is not True:holds.append("WARMUP_NOT_SEPARATE")
    if m["optimizer_steps"]<minimum_steps or m["training_tokens"]<minimum_tokens:holds.append("INSUFFICIENT_PILOT")
    if m["peak_vram_bytes"]>config["vram_bytes"]*(1-minimum_vram_headroom):holds.append("VRAM_HEADROOM")
    if m["peak_host_ram_bytes"]>config["host_ram_bytes"]*(1-minimum_ram_headroom):holds.append("RAM_HEADROOM")
    if m.get("finite_gradients_verified") is not True:holds.append("GRADIENT_CHECK")
    if m.get("checkpoint_resume_verified") is not True or m["checkpoint_count"]<1:holds.append("CHECKPOINT_RESTORE")
    if m.get("paired_quality_passed") is not True or m["evaluation_count"]<1:holds.append("QUALITY_EVIDENCE")
    if m.get("complete_workload_accounting") is not True:holds.append("INCOMPLETE_TIMING")
    tokens_per_step=m["training_tokens"]/m["optimizer_steps"]
    steps=math.ceil(config["training_token_budget"]/tokens_per_step)
    checkpoint_interval=config["checkpoint_interval_steps"];eval_interval=config["evaluation_interval_steps"]
    if type(checkpoint_interval) is not int or checkpoint_interval<1 or type(eval_interval) is not int or eval_interval<1:raise ValueError("Invalid cadence")
    train=steps*m["train_seconds"]/m["optimizer_steps"]
    checkpoint=math.ceil(steps/checkpoint_interval)*m["checkpoint_seconds"]/max(1,m["checkpoint_count"])
    evaluation=math.ceil(steps/eval_interval)*m["evaluation_seconds"]/max(1,m["evaluation_count"])
    total=m["startup_seconds"]+train+checkpoint+evaluation
    return {"key":key,"ready":not holds,"holds":holds,"nonpadding_tokens_per_second":m["training_tokens"]/m["train_seconds"],"projected_steps":steps,"projected_seconds":total,"components_seconds":{"startup":m["startup_seconds"],"training":train,"checkpoint":checkpoint,"evaluation":evaluation},"input_wait_fraction":m["input_wait_seconds"]/m["train_seconds"],"projection_not_guarantee":True}

def choose(candidates):
    """Select fastest measured quality-eligible configuration of same workload."""
    candidates=list(candidates)
    if not candidates:raise ValueError("No pilots")
    reference=candidates[0][0]
    if any(any(c.get(k)!=reference.get(k) for k in QUALITY_KEYS) for c,_ in candidates):raise ValueError("Quality-defining settings differ")
    results=[assess(c,m) for c,m in candidates]
    eligible=[r for r in results if r["ready"]]
    return {"selected":min(eligible,key=lambda r:r["projected_seconds"]) if eligible else None,"pilots":results,"full_training_started":False}

def acceleration_policy():
    return {"objective":"minimum measured end-to-end time at unchanged acceptance criteria",
            "cpu":["NumPy vectorization","Numba JIT without fastmath","SIMD/BLAS","bounded workers and thread pools","mmap","Arrow/Polars","async bounded I/O"],
            "gpu":["native CUDA kernels","validated Triton/compiled kernels","attention backend benchmarking","mixed precision only with parity","activation checkpointing only when useful","no unnecessary host/device offload"],
            "training":["cache tokenization once","length bucketing and packing with verified masks","autotune microbatch and accumulation at fixed effective batch","short representative pilot","measure nonpadding tokens/sec","reuse unchanged work","checkpoint optimizer/RNG/data cursor","measure evaluation generation cost separately"],
            "parameter_groups":PARAMETERS,"full_training_started":False,"actual_runtime_verified":False}
