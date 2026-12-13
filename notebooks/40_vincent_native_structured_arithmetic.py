# Databricks notebook source
"""Continue the existing sampled native model, no reinitialization or external model calls."""
import hashlib,json,math,random,sys,tempfile,time
from pathlib import Path
import torch
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"vincent/neural_fusion/arithmetic_continuation.py").is_file()),None)
if root is None: raise RuntimeError("Pinned source missing")
sys.path.insert(0,str(root))
from vincent.neural_fusion.arithmetic_continuation import curriculum,score_outputs
from vincent.neural_fusion.structured_arithmetic import make_curriculum,score
from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,partition_pilot_rows,select_pilot_rows,_collate_batch
from vincent.neural_fusion.vincent_native.functional_verification import verify_checkpoint_roundtrip,verify_peer_functional_contributions
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint,sha
volume=Path("/Volumes/workspace/default/vincent_checkpoints")
src=volume/"native_sampled_peer_a10_arithmetic_v2"
dest=volume/"native_sampled_peer_a10_structured_v3"
inputs=volume/"native_unification_inputs_v2"
if dest.exists(): raise RuntimeError("Preserve existing candidate")
expected="330943887ece7469786b96c6a921a901c095daa07001c04ff793c56b72c560de"
marker=json.loads((src/"VINCent_COMPLETE.json").read_text())
if marker["manifest_sha256"]!=expected or sha(src/"provenance_manifest.json")!=expected: raise RuntimeError("Parent checkpoint mismatch")
for n,h in marker["files"].items():
    if Path(n).name!=n or sha(src/n)!=h: raise RuntimeError("Parent shard mismatch")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0): raise RuntimeError("A10G required")
torch.set_num_threads(2)
torch.manual_seed(261215)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.cuda.reset_peak_memory_stats()
t0=time.monotonic()
model,tok,manifest=load_vincent_checkpoint(src)
model=model.cuda()
if len(model.peer_ids)!=27: raise RuntimeError("Peer count mismatch")
old_train,old_eval,generated_receipt=curriculum()
train,eval_rows=make_curriculum()
registered,_=load_verified_trading_corpus(inputs/"corpus")
registered_val,_=load_pinned_validation(inputs/"validation")
partition_pilot_rows(registered+registered_val+train+eval_rows+old_eval)
shorts=[]
for row in train:
    enc=tok.encode_chat(row["messages"],max_length=512)
    if enc is None: raise RuntimeError("Short curriculum exceeds context")
    shorts.append({**enc,"row_id":row["id"]})
replay,_=select_pilot_rows(tok,registered,max_length=512,per_kind=256,seed=261215)
held,_=select_pilot_rows(tok,registered_val,max_length=512,per_kind=16,seed=261215)
def evaluate():
    model.eval()
    outputs=[model.generate(tok,r["messages"][0]["content"],max_new_tokens=64,temperature=0.0)["generated_text"] for r in eval_rows]
    return score(eval_rows,outputs)
def eval_old():
    model.eval()
    return score_outputs(old_eval,[model.generate(tok,r["messages"][0]["content"],max_new_tokens=64,temperature=0.0)["generated_text"] for r in old_eval])
def eval_ce():
    model.eval(); n=0; total=0.
    with torch.no_grad():
        for i in range(0,len(held),4):
            x,y=(v.cuda() for v in _collate_batch(held[i:i+4],tok.pad_token_id))
            k=int((y[:,1:]!=-100).sum().item())
            loss=float(model(x,labels=y)["ce_loss"].item())
            if not math.isfinite(loss) or k==0: raise RuntimeError("Invalid replay CE")
            total+=loss*k;n+=k
    return total/n
before=evaluate();old_before=eval_old();before_ce=eval_ce()
rng=random.Random(261215);rng.shuffle(shorts);rng.shuffle(replay)
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.001,weight_decay=0.01)
steps=384;seen=set();seen_replay=set();losses=[]
for i in range(steps):
    model.train()
    a=[shorts[(i*6+j)%len(shorts)] for j in range(6)]
    b=[replay[(i*2+j)%len(replay)] for j in range(2)]
    seen.update(x["row_id"] for x in a);seen_replay.update(x["row_id"] for x in b)
    x,y=(v.cuda() for v in _collate_batch(a+b,tok.pad_token_id))
    opt.zero_grad(set_to_none=True)
    q=model(x,labels=y)
    if not torch.isfinite(q["loss"]): raise RuntimeError("Nonfinite training")
    q["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    opt.step();losses.append(float(q["ce_loss"].item()))
after=evaluate();old_after=eval_old();after_ce=eval_ce()
x,y=(v.cuda() for v in _collate_batch(shorts[:2],tok.pad_token_id))
functional=verify_peer_functional_contributions(model,x,y)
with tempfile.TemporaryDirectory(prefix="vincent-arithmetic-") as tmp:
    cp=Path(tmp)/"candidate"
    check=verify_checkpoint_roundtrip(model,tok,cp,x,extra_provenance={"parent_manifest_sha256":expected,"fresh_optimizer":True,"scope":"structured_arithmetic_research_candidate","published_publicly":False})
    private=preserve_private_checkpoint(cp,dest)
report={"status":"A10G_STRUCTURED_ARITHMETIC_COMPLETED","gpu":torch.cuda.get_device_name(0),"parent_manifest_sha256":expected,
"steps":steps,"arithmetic_examples_visited":len(seen),"replay_examples_visited":len(seen_replay),"train_loss":[losses[0],losses[-1]],
"generated":generated_receipt,"structured_train_count":len(train),"structured_val_count":len(eval_rows),"before":before,"after":after,"old_before":old_before,"old_after":old_after,"registered_validation_ce":[before_ce,after_ce],
"peer_count":functional["peer_count_verified"],"collapsed_behaviors":functional["collapsed_duplicate_peer_behaviors"],
"checkpoint_reload_exact":check["reload_exact_equal"],"checkpoint":private,"elapsed_seconds":round(time.monotonic()-t0,2),
"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"fresh_optimizer":True,"production_ready":False,"general_phase_locked":True,
"promotion_allowed":False,"full_model_fusion":False,"fresh_external_acceptance":False}
if "spark" in globals(): report["effective_runner_sha256"]=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest()
with (dest/"arithmetic-report.json").open("x") as f: json.dump(report,f,indent=2,allow_nan=False)
dbutils.notebook.exit(json.dumps(report,allow_nan=False))
