# Databricks notebook source
# Actual-parent coding/debugging microdiagnostic: no optimizer steps, no persistent writes.
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Original coding/debugging read-only microdiagnostic; not training or promotion."""
import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
PINS={"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_round7_complete/__init__.py":"ebaec5fbb6255e1d9b929301b7fb3e199c208923","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_learning/__init__.py":"db29f31580f44861eb4c565bef886f2c77a621cc","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/__init__.py":"8aed73f2cc5f02b224b364244157f2f92ed65269","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","experiments/v9b_round7_pilot/runtime.py":"375440bb848d6e9d3deec6bf2dc3e2e1fa0cb126","experiments/v9b_round7_revision/__init__.py":"a226bcbc5ccb6f394660421db3ede3e2d03dc5db","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/vincent_unified/unified_native.py":"9899648ed7c1ebbdb8e12336846d0a8459e4bc5f","experiments/vincent_unified/unified_native_child.py":"5e374899a2312f8194da300bf6a44d9e5c22133d","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/learning_core/__init__.py":"354fc5fbcc6c0920aaa8631c4a273ff2d2e39ac7","vincent/learning_core/cycle.py":"1843c731a4079dcfeb9bd71448de83e16e82897a","vincent/learning_core/encoding.py":"99de3e44aaaa846d42294774d65b730bd9193250","vincent/learning_core/tasks.py":"e41349543b19e155174cb9a99f40a5780ae7c892","vincent/learning_core/train.py":"55c26d862d601a89d770e954f16d9c895fd4636b","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/build_trading_corpus.py":"798ad22ecb121ffde19835b074f30ddf0dde45b0","vincent/neural_fusion/cloud_execution.py":"72d6de9057746f560d28f1b288c9aefa77a02ad2","vincent/neural_fusion/expanded_fusion.py":"9c6968201eac03217f71cc98be235d1d0f061936","vincent/neural_fusion/frontier_datasets.py":"67c437612276f3bd12d29474520bfd7aca82a430","vincent/neural_fusion/fusion_architecture.py":"cbd1e9124cbad3ff15e7a34ff1b63f57d7e6da29","vincent/neural_fusion/fusion_optimization.py":"f65a0325616f5b13e62906aa4a5409f48594fa19","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/source_review.py":"c05e3fdb43e96b66f3e3bebe3fab3132477d5d06","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/unified_trading.py":"9be781ec36f9976785538368654a6b8e3fe491d9","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"27ff7c16506f56218a2e4eeec3db3925bc2e824c","vincent/neural_fusion/vincent_native/generated_references.py":"ba4765a2f8e118646a29dfecd28d54eb5a5aeda2","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f"}
CHILD=r'''import hashlib,json,os,resource,sys,time
from pathlib import Path

scratch=Path(sys.argv[1])
deadline=float(sys.argv[2])
GIB=1024**3
status={"status":"HOLD","stage":"ADMISSION","actual_model":False,"parent_unchanged":None,
        "optimizer_steps":0,"remote_bytes_written":0,"promotion_allowed":False,
        "quality_claim_allowed":False,"task_results":[]}
def save():
    p=scratch/"receipt.tmp"
    p.write_text(json.dumps(status,sort_keys=True,allow_nan=False))
    p.replace(scratch/"receipt.json")
def require(ok,message):
    if not ok:
        raise ValueError(message)
# Authored internal diagnostics only. No third-party dataset, no training rows.
# Coding questions are choice/trace diagnostics, NOT code-generation or SWE benchmarks.
# Compute expected output with Python on fixed author-written data, never model output.
tasks=[
 ("trace-list","coding","x=[3,1,4]; print(x[-2]+len(x))",("6","4","5","3"),str([3,1,4][-2]+len([3,1,4]))),
 ("trace-map","coding","d={'a':2}; print(d.get('b',5)-d['a'])",("5","2","3","7"),str({"a":2}.get("b",5)-{"a":2}["a"])),
 ("trace-loop","coding","s=0\nfor n in [2,5,8]:\n if n%2==0: s+=n\nprint(s)",("10","15","8","7"),str(sum(n for n in [2,5,8] if n%2==0))),
 ("fix-bound","debugging","All valid indices of xs?",("range(len(xs)+1)","range(1,len(xs))","range(len(xs)-1)","range(len(xs))"),"range(len(xs))"),
 ("fix-default","debugging","Read d[k], default 0, no edits?",("d[k]","d.get(k,0)","d.pop(k)","len(d)"),"d.get(k,0)"),
 ("logic-control","reasoning","(12-5)*2 = ?",("7","24","14","2"),str((12-5)*2)),
]
# Resume only the three missing records from 482740778556961.
tasks=tasks[3:]
letters="ABCD"
data_digest=hashlib.sha256(json.dumps(tasks,sort_keys=True,separators=(",",":")).encode()).hexdigest()
status["task_set_sha256"]=data_digest
status["protocol"]="recovery-v2"
before=None
try:
    from experiments.v9b_round7_pilot.admit import private,VOLUME
    private()
    require(scratch.is_absolute() and scratch.is_dir() and not scratch.is_symlink() and scratch.stat().st_uid==os.geteuid(),"private scratch")
    status["stage"]="CPU_PREFLIGHT"
    from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
    threads=preflight_unified_actual()
    require(threads==4,"CPU thread budget")
    import torch
    from experiments.v9b_engine.resources import available_memory
    from bridge.private_v9b_bundle import PARENT,inventory
    from experiments.vincent_unified.unified_native_child import semantic_inventory,TOPOLOGY
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    def guard(ram=GIB):
        require(time.monotonic()<deadline and available_memory()>=ram,"resource envelope")
    status["stage"]="INVENTORY"
    before=inventory(VOLUME)
    require(len(before)==16,"immutable inventory")
    status["stage"]="LOAD"
    guard(6*GIB)
    model,tok,_=restore_expanded_checkpoint(VOLUME/PARENT)
    topology=semantic_inventory(model)
    require(topology=={"parameters":TOPOLOGY["parameters"],"persistent":TOPOLOGY["persistent"],
         "semantic":TOPOLOGY["semantic"],"peer_banks":TOPOLOGY["peers"],"expansion_blocks":TOPOLOGY["blocks"]},"parent topology")
    for p in model.parameters():
        require(p.device.type=="cpu","CPU only")
        p.requires_grad_(False)
    model.eval()
    status.update(actual_model=True,semantic_coefficients=topology["semantic"],
           full_parameters=topology["parameters"],persistent_coefficients=topology["persistent"],
           peer_banks=topology["peer_banks"],expansion_blocks=topology["expansion_blocks"],threads=threads)
    stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    options=[tok.encode(letter) for letter in letters]
    require(all(len(ids)==1 for ids in options) and len(set(map(tuple,options)))==4,"choice tokens")
    option_ids=[ids[0] for ids in options]
    def attempt(prompt, key, prefix, item):
        status["stage"]=prefix.upper()+"_ENCODE"
        ids=tok.encode(tok.render_chat([{"role":"user","content":prompt}],add_generation_prompt=True))
        item[prefix+"_length"]=len(ids)
        limit=min(160,model.max_seq_len-6)
        status["stage"]=prefix.upper()+"_LENGTH"
        save()
        if not 0<len(ids)<=limit:
            item[prefix+"_too_long"]=True
            return None
        status["stage"]=prefix.upper()+"_DECODE"
        save()
        cur=torch.tensor([ids],dtype=torch.long,device="cpu")
        output=[]
        start=time.monotonic()
        with torch.no_grad():
            for step in range(6):
                guard()
                scores=model(cur)["logits"][0,-1]
                require(bool(torch.isfinite(scores).all()),"invalid scores")
                if step==0:
                    # Report forced choice separately from unrestricted generation.
                    item[prefix+"_choice_correct"]=letters[int(scores[option_ids].argmax())]==key
                token=int(scores.argmax())
                output.append(token)
                if token in stop:
                    break
                cur=torch.cat((cur,torch.tensor([[token]])),dim=1)
        answer=tok.decode(output,skip_special_tokens=True).strip()
        item[prefix+"_seconds"]=round(time.monotonic()-start,3)
        item[prefix+"_count"]=len(output)
        item[prefix+"_format_valid"]=len(answer)==1 and answer in letters
        item[prefix+"_correct"]=answer==key
        return answer==key

    for index,(task_id,domain,q,choices,expected) in enumerate(tasks,4):
        item={"index":index,"retry_attempted":False,"complete":False}
        status["task_results"].append(item)
        status["stage"]="CHECKER"
        require(len(set(choices))==len(choices)==4 and expected in choices,"checker")
        key=letters[choices.index(expected)]
        prompt=q+"\n"+"\n".join(f"{k}:{v}" for k,v in zip(letters,choices))+"\nLetter only."
        first=attempt(prompt,key,"first",item)
        if first is False:
            item["retry_attempted"]=True
            save()
            item["complete"]=attempt(prompt+"\nWrong. Retry.",key,"retry",item) is not None
        else:
            item["complete"]=first is True
        save()
    status["stage"]="COVERAGE"
    require(len(status["task_results"])==3 and all(x["complete"] for x in status["task_results"]),"coverage")
    status["status"]="COMPLETE"
except BaseException as exc:
    status["error_type"]=type(exc).__name__
finally:
    if before is not None:
        try:
            status["parent_unchanged"]=inventory(VOLUME)==before
        except BaseException:
            status["parent_unchanged"]=None
        if status["parent_unchanged"] is not True:
            status["status"]="HOLD"
            status["stage"]="PARENT_READBACK"
    status["peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    save()
'''
BUDGET_SECONDS=900
start=time.monotonic()
status="NATIVE_READONLY_CODING_HOLD"
metrics={"actual_model":False,"optimizer_steps":0,"remote_bytes_written":0,
         "promotion_allowed":False,"quality_claim_allowed":False,"stage":"SOURCE"}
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
    with tempfile.TemporaryDirectory(prefix="vincent-readonly-coding-",dir="/tmp") as tmp:
        metrics["stage"]="CHILD"
        outcome=None
        try:
            subprocess.run([sys.executable,"-c",CHILD,tmp,str(deadline)],cwd=root,
                           check=True,timeout=max(1,deadline-time.monotonic()),
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
            outcome=type(exc).__name__
        p=Path(tmp)/"receipt.json"
        if p.is_file() and not p.is_symlink() and p.stat().st_size<256*1024:
            metrics.update(json.loads(p.read_text()))
        if outcome is not None:
            metrics["status"]="HOLD"
            metrics["subprocess_failure"]=outcome
        if metrics.get("status")=="COMPLETE" and metrics.get("parent_unchanged") is True and metrics.get("actual_model") is True:
            status="NATIVE_READONLY_CODING_COMPLETE"
        else:
            status+="_"+metrics["stage"]+"_"+metrics.get("error_type",outcome or "INCOMPLETE")
except Exception as exc:
    metrics["error_type"]=type(exc).__name__
metrics["elapsed_s"]=round(time.monotonic()-start,3)
metrics["peak_rss_bytes"]=max(metrics.get("peak_rss_bytes",0),resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu","quality_claim_allowed":False,
    "promotion_allowed":False,"quality_gate":{"status":status,"result":metrics}},sort_keys=True,allow_nan=False))
