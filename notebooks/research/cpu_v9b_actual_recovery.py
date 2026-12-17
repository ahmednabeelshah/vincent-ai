# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Actual V9B native Journal/GitHub restore and next-step parity. Private CPU only.
No learning claim, no promotion, no validation optimization. One snapshot.
"""
import gc
import json
import os
import re
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

started=time.monotonic()
stage="ADMISSION"
metrics=dict(actual_model=False,optimizer_steps=0,promotion_allowed=False)
def guard():
    if time.monotonic()-started>2400:
        raise TimeoutError("bounded actual recovery")
def require(ok,message):
    if not ok:
        raise ValueError(message)

try:
    require(os.environ.get("GITHUB_ACTIONS")!="true" and
            os.environ.get("VINCENT_CPU_PROFILE")!="github-public","private executor only")
    volume=Path("/Volumes/workspace/default/vincent_checkpoints")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"bridge/github_journal.py").is_file() and (p/"experiments/v9b_engine/checkpoint.py").is_file())
    sys.path.insert(0,str(root))
    from bridge import checkpoint_custody as c
    from bridge.private_v9b_bundle import inventory,PARENT,MANIFEST,sha
    entry=root/"notebooks/research/cpu_v9b_actual_recovery.py"
    # Databricks authenticates the owner who writes this dedicated approval key.
    # The execution principal has READ, not WRITE or MANAGE, on the scope.
    # This is an owner attestation, not a purported provider-signed receipt.
    approval_key="actual-recovery-admission"
    def read_grant():
        return json.loads(dbutils.secrets.get("vincent-backup",approval_key))
    grant=read_grant()
    require(grant["entry_sha256"]==sha(entry) and grant["parent"]==MANIFEST
            and c.COMMIT.fullmatch(grant["source"])
            and grant["approval_type"]=="owner-databricks-secret-acl-v1"
            and all(grant[k] is True for k in ("free_only_verified","owner_reviewed","private_acl_verified",
                "single_writer_verified","both_registries_idle_at_admission","ci_verified"))
            and type(grant["issued"]) is int and type(grant["expires"]) is int
            and grant["issued"]<=time.time()<grant["expires"]<=grant["issued"]+7200,"invalid admission")
    def lease():
        guard()
        require(time.time()<grant["expires"] and read_grant()==grant,"admission changed")
    from bridge.github_journal import GitHubStore
    github=grant["github_admission"]
    require(github["remaining_transfer_bytes"]>=4*1024**3 and
            github["remaining_transfer_bytes"]<=5*1024**3,"bounded transfer allocation")
    # One snapshot and full readbacks only. Provider evidence must be independently
    # issued by the authenticated coordinator; this notebook never creates grants.
    lease()
    from experiments.v9b_r3.cpu_runtime import available_threads,preflight
    threads=available_threads(4)
    if hasattr(os,"sched_setaffinity"):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:threads])
    os.environ.update(CUDA_VISIBLE_DEVICES="",NUMBA_THREADING_LAYER="workqueue",
                      OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),
                      NUMBA_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1")
    require(preflight()==threads,"thread preflight")
    import torch,numpy,numba,llvmlite,safetensors
    torch.use_deterministic_algorithms(True)
    numba.set_num_threads(threads)
    require((torch.__version__.split("+")[0],numpy.__version__,numba.__version__,
             llvmlite.__version__,safetensors.__version__)==
            ("2.11.0","2.2.6","0.61.2","0.44.0","0.7.0"),"dependency drift")
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.checkpoint import Journal
    from experiments.v9b_engine.durable_fit import DurableJournal
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import tensors,digest
    from experiments.v9b_round5.learning import objective,ARMS
    from experiments.v9b_r3.round45_data_boundary import select_parity_rows,deny_keys
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    require(available_memory()>=3200*1024**2,"private CPU headroom")
    require(shutil.disk_usage("/tmp").free>=4*1024**3,"private scratch headroom")
    stage="PARENT"
    before=inventory(volume)
    require(len(before)==16,"parent inventory")
    def load():
        lease()
        m,t,_=restore_expanded_checkpoint(volume/PARENT)
        require(len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56
                and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059
                and len(list(m.buffers()))==256,"actual parent inventory")
        return m.train().requires_grad_(True),t
    m,tok=load()
    metrics.update(actual_model=True,cpu_threads=threads)
    stage="DATA"
    train,_=load_verified_trading_corpus(volume/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(volume/"native_unification_inputs_v2/validation")
    hist,panel=build_panels(train,val)
    require(panel["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
    rows=select_parity_rows(tok,train,deny_keys(hist+fresh_tasks(seed=261219,per_family=4),val),
                            lease,max_width=min(256,m.max_seq_len),stats={})
    del train,val,hist,tok
    gc.collect()
    parent_hash=tensors(m.state_dict().items())
    frozen=tensors(m.named_buffers())
    binding=digest(["actual-recovery-v1",grant["source"],sha(entry),MANIFEST,parent_hash,
                    [list(r.ids) for r in rows],[r.prompt for r in rows],threads,261220,"paged-reference"])
    # A native Journal-compatible state adapter, using the already parity-verified
    # original reentrant objective and paged Adam, not an alternate model.
    def make_tr(model,scratch):
        params=dict(model.named_parameters())
        return SimpleNamespace(m=model,params=params,opt=Adam(model,1e-5,storage="paged",scratch=scratch),
                               groups=[list(params)],policy=SimpleNamespace(schedule="full"),
                               completed=0,ready=True,bad=False)
    def snapshot(tr):
        return dict(step=tr.completed,weights=tensors(tr.params.items()),
                    moments=tensors(tr.opt.items()),counts=digest(tr.opt.count),
                    rng=tensors([("rng",torch.random.get_rng_state())]),
                    frozen=tensors(tr.m.named_buffers()))
    def update(tr,row):
        lease()
        tr.m.zero_grad(set_to_none=True)
        loss,_=objective(tr.m,row,ARMS["control"],tr.completed+row.phase,(0,1,2),reference=True)
        require(torch.isfinite(loss),"nonfinite loss")
        loss.backward()
        require(all(p.grad is not None for p in tr.params.values()),"missing gradient")
        norm=torch.nn.utils.clip_grad_norm_(list(tr.params.values()),1.,foreach=False,error_if_nonfinite=True)
        tr.opt.step(list(tr.params))
        tr.completed+=1
        metrics["optimizer_steps"]+=1
        require(tensors(tr.m.named_buffers())==frozen,"frozen mutation")
        return dict(loss=float(loss.detach()),norm=float(norm))
    stage="SAVE"
    with tempfile.TemporaryDirectory(prefix="vincent-actual-recovery-") as tmp:
        scratch=Path(tmp)
        tr=make_tr(m,scratch)
        try:
            # Existing remote state means this unique experiment was already
            # started; do not duplicate, overwrite or manufacture new evidence.
            probe=GitHubStore(binding,grant["source"],github,dbutils.secrets.get)
            try:
                require(probe.latest() is None,"existing recovery attempt; reconcile first")
            finally:
                probe.close()
            torch.manual_seed(261220)
            with DurableJournal(scratch/"original",binding,grant["source"],grant["volume_admission"],
                                github_admission=github,secret_reader=dbutils.secrets.get) as log:
                require(log.restore(tr) is None,"unexpected existing state")
                update(tr,rows[0])
                saved=snapshot(tr)
                require(saved["step"]==1 and len(tr.opt.count)==395 and set(tr.opt.count.values())=={1},"optimizer coverage")
                meta={"test":"actual-recovery-v1","step":1}
                generation=log.save(tr,meta)
                require(len(log.github_published)==1 and len(log.published)==1,"automatic save missing")
                cid=log.github_published[0][1]
                metrics.update(checkpoint_id=cid,release_id=log.github.rel["id"],
                               snapshot_bytes=sum(p.stat().st_size for p in generation.iterdir()),
                               upload_verified=True,optimizer_tensors=395)
                remaining=log.github.remaining
                stage="UNINTERRUPTED"
                control_loss=update(tr,rows[1])
                control=snapshot(tr)
        finally:
            tr.opt.close()
        del tr,m
        gc.collect()
        stage="FRESH_RESTORE"
        m,tok=load()
        del tok
        require(tensors(m.state_dict().items())==parent_hash,"fresh parent mismatch")
        tr=make_tr(m,scratch)
        try:
            # New empty journal and fresh optimizer; no original local snapshot
            # is used. Enforce remaining transfer budget across both sessions.
            recovery_grant=dict(github,remaining_transfer_bytes=remaining)
            remote=GitHubStore(binding,grant["source"],recovery_grant,dbutils.secrets.get)
            try:
                with Journal(scratch/"fresh",binding) as log:
                    lease()
                    require(remote.restore_latest(log,tr)==(1,cid),"automatic remote discovery")
                    require(log.restore(tr)==meta,"resume metadata")
                    got=snapshot(tr)
                    metrics.update(weights_exact=got["weights"]==saved["weights"],
                                   moments_exact=got["moments"]==saved["moments"],
                                   counts_exact=got["counts"]==saved["counts"],
                                   rng_exact=got["rng"]==saved["rng"],
                                   frozen_exact=got["frozen"]==saved["frozen"],restored_step=got["step"])
                    require(got==saved,"restored training state mismatch")
                    stage="CONTINUATION"
                    actual_loss=update(tr,rows[1])
                    metrics["continuation_exact"]=snapshot(tr)==control and actual_loss==control_loss
                    require(metrics["continuation_exact"],"post-restore update mismatch")
                    metrics["transfer_bytes_charged"]=github["remaining_transfer_bytes"]-remote.remaining
            finally:
                remote.close()
        finally:
            tr.opt.close()
    stage="IMMUTABILITY"
    metrics["parent_unchanged"]=inventory(volume)==before
    require(metrics["parent_unchanged"],"immutable parent changed")
    status="ACTUAL_TRAINING_STATE_RECOVERY_PASS"
except Exception as exc:
    status="ACTUAL_RECOVERY_FAILED_"+stage+"_"+type(exc).__name__
metrics.update(elapsed_seconds=time.monotonic()-started,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "quality_claim_allowed":False,"promotion_allowed":False,
    "quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))
