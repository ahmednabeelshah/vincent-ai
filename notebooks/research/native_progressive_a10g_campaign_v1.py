# Databricks notebook source
# One progressive native training campaign on one A10G: startup checks (device, numerical parity, memory), then adapter stage, then every currently trainable parameter, matched arms, milestone evaluation, marker gated candidate custody in a dedicated volume, resumable training state. Never writes to the parent volume.
# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Progressive native campaign (single job): the planned A1 device parity, A2 adapter training and A3 all-trainable-parameter training run as stages of one job.
A failed startup gate ends the job as HOLD before any training. No restarts between stages. The parent is read from a volume this identity cannot write
to (startup gate); the original volume is only read (the custodian's marker). Candidates and resume states go to the dedicated candidate volume; a later job with the same configuration continues from the newest state."""
import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path

PINS={"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/native_diagnostic_v2/__init__.py":"e495b099b3ed965a25bedcc13fddc27d5e041121","experiments/native_diagnostic_v2/driver.py":"dd6efdea4899bbf20c5e49ddd23e97fd45709ba9","experiments/native_diagnostic_v2/scoring.py":"755832b4efca1ad86b0a13c2d5f7e2b47b5c44aa","experiments/native_diagnostic_v2/tasks.py":"16f6eb284a9fab0f82f191e429614d70d2938193","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_round7_complete/__init__.py":"ebaec5fbb6255e1d9b929301b7fb3e199c208923","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_learning/__init__.py":"db29f31580f44861eb4c565bef886f2c77a621cc","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/__init__.py":"8aed73f2cc5f02b224b364244157f2f92ed65269","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","experiments/v9b_round7_pilot/runtime.py":"375440bb848d6e9d3deec6bf2dc3e2e1fa0cb126","experiments/v9b_round7_revision/__init__.py":"a226bcbc5ccb6f394660421db3ede3e2d03dc5db","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/vincent_unified/unified_native.py":"9899648ed7c1ebbdb8e12336846d0a8459e4bc5f","experiments/vincent_unified/unified_native_child.py":"5e374899a2312f8194da300bf6a44d9e5c22133d","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/learning_control/__init__.py":"354043eea1c1d8085dc35268ec2902ec8f8ce7ad","vincent/learning_control/campaign.py":"0662c65f582b75f62064fa05267944653c837c0e","vincent/learning_control/control.py":"e8042cffc231cff12db0e8d120c383bff114aa04","vincent/learning_control/device_runtime.py":"4d0394daa5bc4c91b949301dc1eb97ec467d0ac6","vincent/learning_control/gap.py":"bff5f1ca2ecc69a5fbe2a650b533dc0798a2427b","vincent/learning_control/gapb.py":"8e9f1930ed99105d885d80bc0c2ff98906825e7e","vincent/learning_control/lowmem.py":"2baf2212fc7fc91b8bc940b75d37bd22830c6802","vincent/learning_control/mechanisms.py":"4ceddd6982d4f0542ddbc112f6f5e50837e9b482","vincent/learning_control/native_job.py":"88f4776e0c72158aff412876da321f3bc5e85fe1","vincent/learning_control/report.py":"1650828352e87f35041c2a86047968f3dbaf67aa","vincent/learning_control/parent_vault.py":"c8b671ad16ed402ced1007a82e11aacdab830ed7","vincent/learning_control/resume.py":"c607c15987c9f2c3ac11879ffef5d39687e10c83","vincent/learning_control/scope.py":"aa6bfff2614f320f0f3fc8c0577b1c48d3323d17","vincent/learning_control/traces.py":"c0e959515e27aae9794f44c1e9edf523248b814a","vincent/learning_core/__init__.py":"354fc5fbcc6c0920aaa8631c4a273ff2d2e39ac7","vincent/learning_core/cycle.py":"1843c731a4079dcfeb9bd71448de83e16e82897a","vincent/learning_core/encoding.py":"99de3e44aaaa846d42294774d65b730bd9193250","vincent/learning_core/tasks.py":"e41349543b19e155174cb9a99f40a5780ae7c892","vincent/learning_core/train.py":"55c26d862d601a89d770e954f16d9c895fd4636b","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/build_trading_corpus.py":"798ad22ecb121ffde19835b074f30ddf0dde45b0","vincent/neural_fusion/cloud_execution.py":"72d6de9057746f560d28f1b288c9aefa77a02ad2","vincent/neural_fusion/expanded_fusion.py":"9c6968201eac03217f71cc98be235d1d0f061936","vincent/neural_fusion/frontier_datasets.py":"67c437612276f3bd12d29474520bfd7aca82a430","vincent/neural_fusion/fusion_architecture.py":"cbd1e9124cbad3ff15e7a34ff1b63f57d7e6da29","vincent/neural_fusion/fusion_optimization.py":"f65a0325616f5b13e62906aa4a5409f48594fa19","vincent/neural_fusion/kimi_situ_expansion.py":"039f12bd30107ce2cf9cc460a9b199f0603abeda","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/source_review.py":"c05e3fdb43e96b66f3e3bebe3fab3132477d5d06","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/unified_trading.py":"9be781ec36f9976785538368654a6b8e3fe491d9","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"27ff7c16506f56218a2e4eeec3db3925bc2e824c","vincent/neural_fusion/vincent_native/generated_references.py":"ba4765a2f8e118646a29dfecd28d54eb5a5aeda2","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f"}

CHILD=r'''import hashlib,json,os,resource,sys,time
from pathlib import Path

scratch=Path(sys.argv[1])
deadline=float(sys.argv[2])
cfg=json.loads(sys.argv[3])
GIB=1024**3
CAMPAIGN_ID="native-progressive-a10g-v1"
status={"status":"HOLD","stage":"ADMISSION","actual_model":False,"parent_unchanged":None,"device":"none",
        "remote_bytes_written":0,"promotion_allowed":False,"quality_claim_allowed":False,
        "protocol":"native-progressive-a10g-campaign-v1","campaign_id":CAMPAIGN_ID}
def save():
    p=scratch/"receipt.tmp"
    try:
        text=json.dumps(status,sort_keys=True,allow_nan=False)
    except ValueError:
        raw=json.dumps(status,sort_keys=True,default=str).replace("-Infinity","null").replace("Infinity","null").replace("NaN","null")
        text=json.dumps(json.loads(raw),sort_keys=True,allow_nan=False)
    p.write_text(text)
    p.replace(scratch/"receipt.json")
class Gate(ValueError):
    pass
def require(ok,message):
    if not ok:
        raise Gate(message)
before=None
try:
    from experiments.v9b_round7_pilot.admit import private,VOLUME
    private()
    require(scratch.is_absolute() and scratch.is_dir() and not scratch.is_symlink() and scratch.stat().st_uid==os.geteuid(),"private scratch")
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(4)
    status["stage"]="DEVICE"
    from vincent.learning_control import device_runtime as D
    dev=D.admit_a10g(int(cfg["min_free_gib"])*GIB)
    status.update(device="cuda",gpu_free_bytes=dev["free_bytes"],gpu_total_bytes=dev["total_bytes"],tf32_off=True,torch_cuda_build=int(str(torch.version.cuda or "0").replace(".","")))
    from experiments.v9b_engine.resources import available_memory
    from bridge.private_v9b_bundle import PARENT,inventory
    from experiments.vincent_unified.unified_native_child import semantic_inventory,TOPOLOGY
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    def guard():
        available=available_memory()
        status["available_bytes_min"]=min(status.get("available_bytes_min",available),available)
        require(time.monotonic()<deadline,"deadline")
        require(available>=int(cfg["host_free_gib"])*GIB,"host memory below guard")
    status["stage"]="PARENT_VAULT"
    from vincent.learning_control.parent_vault import parent_source
    source,facts=parent_source(VOLUME,Path(cfg["parent_vault"]),require=bool(cfg["require_parent_vault"]))
    status.update(facts)
    status["stage"]="INVENTORY"
    before=inventory(source)
    require(len(before)==16,"immutable inventory")
    status["stage"]="LOAD"
    guard()
    model,tok,_=restore_expanded_checkpoint(source/PARENT)
    topology=semantic_inventory(model)
    require(topology=={"parameters":TOPOLOGY["parameters"],"persistent":TOPOLOGY["persistent"],
         "semantic":TOPOLOGY["semantic"],"peer_banks":TOPOLOGY["peers"],"expansion_blocks":TOPOLOGY["blocks"]},"parent topology")
    for p in model.parameters():
        require(p.device.type=="cpu" and p.dtype==torch.float32,"fp32 cpu parent")
    status.update(actual_model=True,semantic_coefficients=topology["semantic"],full_parameters=topology["parameters"],
                  persistent_coefficients=topology["persistent"],peer_banks=topology["peer_banks"],expansion_blocks=topology["expansion_blocks"])
    from vincent.learning_control import campaign as CP,mechanisms as M
    model=M.ControlLM(model,())
    tail=[]
    def log(message):
        tail.append(str(message)[:160])
        del tail[:-30]
        status["progress_tail"]=list(tail)
        save()
    status["stage"]="CAMPAIGN"
    save()
    marker_root=VOLUME/cfg["custody_namespace"]                  # authorization is read from the parent volume, never written
    volume=Path(cfg["candidate_volume"])
    root=volume/CAMPAIGN_ID
    status["candidate_volume_mounted"]=volume.is_dir()
    if volume.is_dir():
        root.mkdir(exist_ok=True)
    res=CP.run_campaign(model,tok,cfg,device="cuda",deadline=deadline-float(cfg["finish_reserve_s"]),log=log,custody_root=root,marker_root=marker_root,protected=VOLUME,
                        campaign_id=CAMPAIGN_ID,guard=guard)
    status["trained_models_in_inventory"]=len(CP.trained_candidates(root,CAMPAIGN_ID)) if root.is_dir() else 0
    status["receipt"]=res
    status["report"]=CP.flat_report(res)
    status["stage"]=res["stage"]
    status["campaign_status"]=res["status"]
    ok=res["status"]=="COMPLETE" and res.get("frozen_unchanged")==1 and res.get("trainable_restored")==1
    status["status"]="COMPLETE" if ok else ("PARTIAL" if res["status"]=="PARTIAL" else "HOLD")
except BaseException as exc:
    status["error_type"]=type(exc).__name__
    if isinstance(exc,Gate):
        status["error_message"]=str(exc)[:80]
finally:
    if before is not None:
        try:
            status["parent_unchanged"]=inventory(source)==before
        except BaseException:
            status["parent_unchanged"]=None
        if status["parent_unchanged"] is not True:
            status["status"]="HOLD"
            status["stage"]="PARENT_READBACK"
    try:
        status["peak_cuda_bytes"]=int(torch.cuda.max_memory_allocated())
    except BaseException:
        pass
    status["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    save()
'''
BUDGET_SECONDS=16200
CFG={"bs": 8, "candidate_volume": "/Volumes/workspace/default/vincent_candidates", "custody_namespace": "native_progressive_candidates_v1", "finish_reserve_s": 900, "gen_tasks": 64, "host_free_gib": 2, "lr": 0.0005, "max_len": 192, "max_mem_fraction": 0.85, "micro_bs": 8, "parent_vault": "/Volumes/workspace/default/vincent_parent_readonly", "require_parent_vault": True, "micro_bs_options": [8, 4, 2, 1], "milestones": [100, 250, 500, 1000], "min_free_gib": 18, "min_horizon": 500, "n_tf": 64, "n_train": 4096, "parity_batch": 2, "rehearse_n": 2, "require_custody": True, "resume_every": 100, "seed": 0, "switch": 250}
start=time.monotonic()
status="NATIVE_PROGRESSIVE_A10G_CAMPAIGN_V1_HOLD"
metrics={"actual_model":False,"remote_bytes_written":0,"promotion_allowed":False,"quality_claim_allowed":False,"stage":"SOURCE"}
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise ValueError("private job")
    root=next(p.resolve() for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"experiments/vincent_unified/unified_native_child.py").is_file())
    for name,pin in PINS.items():
        f=root/name
        if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(root):
            raise ValueError("source path")
        b=f.read_bytes()
        if hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()!=pin:
            raise ValueError("source binding")
    metrics["source_pins_verified"]=len(PINS)
    deadline=start+BUDGET_SECONDS
    with tempfile.TemporaryDirectory(prefix="vincent-progressive-a10g-v1-",dir="/tmp") as tmp:
        metrics["stage"]="CHILD"
        outcome=None
        try:
            subprocess.run([sys.executable,"-c",CHILD,tmp,str(deadline),json.dumps(CFG)],cwd=root,
                           check=True,timeout=max(1,deadline-time.monotonic()),
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            outcome=type(exc).__name__
        p=Path(tmp)/"receipt.json"
        if p.is_file() and not p.is_symlink() and p.stat().st_size<4*1024*1024:
            metrics.update(json.loads(p.read_text()))
        if outcome is not None:
            metrics["status"]="HOLD"
            metrics["subprocess_failure"]=outcome
        if metrics.get("status")=="COMPLETE" and metrics.get("parent_unchanged") is True and metrics.get("actual_model") is True:
            status="NATIVE_PROGRESSIVE_A10G_CAMPAIGN_V1_COMPLETE"
        elif metrics.get("status")=="PARTIAL" and metrics.get("parent_unchanged") is True:
            status="NATIVE_PROGRESSIVE_A10G_CAMPAIGN_V1_PARTIAL"
        else:
            status+="_"+str(metrics.get("stage"))+"_"+str(metrics.get("error_type",outcome or "INCOMPLETE"))
except Exception as exc:
    metrics["error_type"]=type(exc).__name__
metrics["elapsed_s"]=round(time.monotonic()-start,3)
metrics["peak_rss_bytes"]=max(metrics.get("peak_rss_bytes",0),resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)
# the flat campaign report stays inside result: the bounded run report keeps quality_gate.result only (shown there as quality_gate.metrics)
metrics.pop("receipt",None)
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cuda","quality_claim_allowed":False,
    "promotion_allowed":False,"quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))
