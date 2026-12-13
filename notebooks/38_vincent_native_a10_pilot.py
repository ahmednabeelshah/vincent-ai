# Databricks notebook source
"""A10G sampled-peer research training. No full-model fusion or production promotion."""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
import torch

root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "vincent/neural_fusion/vincent_native/pilot_acceptance.py").is_file()), None)
if root is None:
    raise RuntimeError("Pinned Git source unavailable")
sys.path.insert(0, str(root))
from vincent.neural_fusion.vincent_native.unify_pipeline import run_unification
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha
import safetensors

volume = Path("/Volumes/workspace/default/vincent_checkpoints")
inputs = volume / "native_unification_inputs_v2"
expected = {
    "expert-chunks.json":"c93c282cbfc62ca9efea2b2173c45c8b1fb5b6b8336a516e5b99208edf94f646",
    "terms/receipt.json":"af712da8c472e0c477bb63ac91e1e07bbd5d7690bff00dd14d60a99de92cf7d6",
    "corpus/reference-structured-clean.jsonl":"de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c",
    "corpus/receipt.json":"7a06981049e7c20bf953ccf8c9ac37497eab10b4f1e8be8173bf283a62c245ed",
    "validation/data/quant/corpus_v1/validation.jsonl":"0f17129a923f969effcd04adb64c0ca5f5807e609687fa97258a5da4217a7343",
    "validation/data/quant/real_v2/validation.jsonl":"855ae23f282700bc0fa8316b5f005e3400ce451b593f71b094854d36d14ca3f0",
}
for name,digest in expected.items():
    p=inputs/name
    if not p.is_file() or p.is_symlink() or sha(p)!=digest:
        raise RuntimeError("Staged input mismatch: "+name)
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):
    raise RuntimeError("Expected one A10G GPU")
free,total=torch.cuda.mem_get_info()
if free<12*1024**3:
    raise RuntimeError("Insufficient free VRAM for bounded pilot")
# Do not assert remote storage quota from mount reported capacity. Limit the
# one new research checkpoint to 1 GiB, stop on actual write failure.
dest=volume/"native_sampled_peer_a10_pilot_v1"
if dest.exists():
    raise RuntimeError("Existing checkpoint; reconcile, do not overwrite")
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.cuda.reset_peak_memory_stats()
t0=time.monotonic()
with tempfile.TemporaryDirectory(prefix="vincent-a10-pilot-") as tmp:
    receipt=run_unification(experts_path=inputs/"expert-chunks.json",terms_path=inputs/"terms/receipt.json",
       corpus_dir=inputs/"corpus",validation_root=inputs/"validation",out_dir=Path(tmp),
       d_model=128,num_heads=4,kv_latent_dim=64,num_layers=3,max_seq_len=512,
       num_merges=512,pilot_steps=64,pilot_batch_size=4,train_per_kind=128,validation_per_kind=32,
       expand_references=True,device="cuda",private_checkpoint_dir=dest,arithmetic_probe=True)
    q=receipt["full_27_peer_unification"]
    tr=q["trading_pilot"]
    ck=q["checkpoint_roundtrip"]
    report={"status":"A10G_SAMPLED_PEER_PILOT_COMPLETED","gpu":torch.cuda.get_device_name(0),
       "torch_version":torch.__version__,"cuda_version":torch.version.cuda,
       "elapsed_seconds":round(time.monotonic()-t0,2),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
       "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"total_vram_bytes":total,
       "initial_free_vram_bytes":free,"source_backbone":None,"peer_count":q["peer_count"],
       "source_bytes":q["total_source_payload_bytes_read"],
       "post_training_peers_verified":q["post_pilot_functional_verification"]["peer_count_verified"],
       "collapsed_behaviors":q["post_pilot_functional_verification"]["collapsed_duplicate_peer_behaviors"],
       "train_rows":receipt["corpus"]["training_rows"],"validation_rows":receipt["corpus"]["validation_rows"],
       "steps":tr["steps"],"unique_train_examples_visited":tr["unique_train_examples_visited"],
       "validation_examples":tr["heldout_eval_examples"],
       "train_loss":[tr["initial_train_ce_loss"],tr["final_train_ce_loss"]],
       "validation_loss":[tr["pre_pilot_heldout_ce_loss"],tr["post_pilot_heldout_ce_loss"]],
       "arithmetic":receipt["arithmetic_generation_probe"],
       "checkpoint_reload_exact":ck["reload_exact_equal"],"checkpoint":ck["private_volume"],
       "full_model_fusion":False,"fresh_trading_acceptance":False,"production_ready":False,
       "general_phase_locked":True,"native_fp8_mxfp4_kernel_parity_verified":False}
    if "spark" in globals():
        report["effective_runner_sha256"]=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()
    with (dest/"pilot-report.json").open("x") as fh:
        json.dump(report,fh,indent=2,allow_nan=False)
dbutils.notebook.exit(json.dumps(report,allow_nan=False))
