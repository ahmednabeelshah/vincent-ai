# Databricks notebook source
"""Learn digit primitives on A10G, verify multi-digit composition and native checkpoint identity."""
import hashlib,json,sys,time
from pathlib import Path
import torch
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/digit_arithmetic.py").is_file()),None)
if root is None: raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
from vincent.neural_fusion.digit_arithmetic import train_cell,evaluate,save_component,load_component
from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
from vincent.neural_fusion.vincent_native.pilot_acceptance import sha
from vincent.neural_fusion.structured_arithmetic import make_curriculum,score
from vincent.neural_fusion.arithmetic_continuation import curriculum,score_outputs
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
src=volume/"native_sampled_peer_a10_structured_v3"
dest=volume/"native_sampled_peer_digit_component_v4"
expected="94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a"
if dest.exists(): raise RuntimeError("Preserve existing component")
if sha(src/"provenance_manifest.json")!=expected: raise RuntimeError("Parent manifest mismatch")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0): raise RuntimeError("A10G required")
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.cuda.reset_peak_memory_stats()
t0=time.monotonic()
model,tok,_=load_vincent_checkpoint(src)
if len(model.peer_ids)!=27: raise RuntimeError("Parent peer count mismatch")
# Freeze all language weights; component training is a distinct experiment.
model=model.cuda().eval()
_,old_val=make_curriculum()
_,older_val,_=curriculum()
def generate(rows):
    return [model.generate(tok,r["messages"][0]["content"],max_new_tokens=64,temperature=0.)["generated_text"] for r in rows]
# Re-run actual unconstrained language benchmark, not a typed shortcut.
language=score(old_val,generate(old_val))
older=score_outputs(older_val,generate(older_val))
del model
torch.cuda.empty_cache()
cell,training=train_cell("cuda")
cell=cell.cpu()
typed=evaluate(cell)
restored,checkpoint=save_component(cell,dest,expected)
reloaded=evaluate(load_component(dest,expected))
if typed!=reloaded: raise RuntimeError("Reloaded numerical evaluation mismatch")
report={"status":"A10G_DIGIT_COMPONENT_COMPLETED","gpu":torch.cuda.get_device_name(0),"parent_manifest_sha256":expected,"training":training,"typed_evaluation":typed,
"reloaded_evaluation_exact":typed==reloaded,"checkpoint":checkpoint,"parent_peer_count":27,"language_benchmark":language,"older_language_benchmark":older,
"language_weights_changed":False,"typed_gate_passed":training["correct_states"]==training["states"] and typed["correct"]==typed["tested"],
"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"elapsed_seconds":round(time.monotonic()-t0,2),
"production_ready":False,"promotion_allowed":False,"full_model_fusion":False,"general_phase_locked":True}
if "spark" in globals(): report["effective_runner_sha256"]=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()
with (dest/"report.json").open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
dbutils.notebook.exit(json.dumps(report,allow_nan=False))
