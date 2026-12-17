# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Actual B isolated generated single-addition diagnostic."""
import json,os,sys,time,resource,hashlib
from pathlib import Path
SOURCE_PINS={"experiments/v9b_round7_rate_actual/runtime.py":"44cef81ddb4f308235a431a069fe9c95d0505455","experiments/v9b_round7_rate_actual/selection.py":"58312394804e3af73a4cb2ade65be5e69c2205a3","experiments/v9b_round7_foundation_next/rates.py":"2c5b9bee0258e4a3729ef311b0e3b325e981ce48","experiments/v9b_round7_prerequisites/gradient.py":"371ad8fa46c52c61b8632a24e38869dfd0e98ed4","experiments/v9b_round8/engine.py":"32b4c5ac3456cc89357e50bca25ecaa745c67474","experiments/v9b_round8/profile.py":"09b2cc50163b301403857bbaccf27a38a6644d0a","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_engine/remat.py":"eaf267c2ab273434e893786e324772934251bf70","experiments/v9b_engine/train.py":"178e68d8e3e4f93f237cbc107c599ff15fdde855","experiments/v9b_round5/hardware.py":"360b916737c384b1a5d8c9957a53eabaf7d33a4a","experiments/v9b_round5/scope.py":"2ed02479b8c03007642ed705c403cd0b432a25e8","experiments/v9b_round6/lineage.py":"e96d75b6fa25de729b31974527f69604f72fe0ea","experiments/v9b_r3/cpu_inference_acceleration.py":"224af296795c85c24c927c44b6c9b979bb398976","experiments/v9b_round7_foundation/design.py":"199a7808bfcd91cfa0883e08d194864e665da031","experiments/v9b_round7_foundation/runtime.py":"d83eabf5adae7a47af92b9e934dfc20f61e09c10","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","experiments/v9b_r3/frozen_parent_diagnostic.py":"8db5828af4674512842d912d93e17773333c4a7e","experiments/v9b_round7_pilot/source_stage.py":"3e6509027ea578ee5e4ba6c47f2de14376f1bc55","experiments/v9b_round7_disposable/design.py":"3b216a530bcf67beb71320f2ca6819d549c64fad","experiments/v9b_round7_disposable/runtime.py":"b5bb94de1b26073bd47b2410064f7c82e062c634","experiments/v9b_round7_pilot/runtime.py":"d66875ea8f1a46c23beb68f235757d4a1131ff16","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/round8_adapter.py":"c6f58ce8dff1e299b8adba65732b80a22a4fed30","experiments/v9b_round7_readonly/source.py":"28a04c6f194677303269616f3e00cf9428f09aa0","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round6/data.py":"3a683bff04acc95597326f2935fdafae872b5753","experiments/v9b_r3/round45_data_boundary.py":"5206358c4a78deff0ee798909cf5103406006b03","experiments/v9b_round5/curriculum.py":"3b77f8cdeaaafe3f95c11a15d199b9f1c641b2cb","experiments/v9b_round5/learning.py":"a62fcc3789f523866bf31880419fe5d4291417f5","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f","bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/vincent_b/convert.py":"35e4462abb0039e3e9ee480b8e008540f87e1497","experiments/vincent_b/stream.py":"e4df35a44c1f242b0acfd959a2942fb8994b23f4","experiments/vincent_b/inventory.py":"bd5dab2d72475a6df4a2542aa8c08b7961592cd7","vincent/neural_fusion/expanded_fusion.py":"4a9e863115766f34bdee95b14a821bebe194781d","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","experiments/v9b_round7_prerequisites/curriculum.py":"6aa401e99e0936b32b1393f4fc41cdf0eaa0f9c8"}
RUNTIME_SHA="16c0ec105135bb53ed99a5b42c8de21a00fdab663ab123cdb3559984ae0903e4"
start=time.monotonic()
metrics=dict(actual_model=True,optimizer_steps=0,reference_steps=0,stage="PRIVATE_BOUNDARY",promotion_allowed=False,acceptance_opened=False,persistent_candidate=False)
def guard():
    if time.monotonic()-start>2100:raise TimeoutError("application bound")
try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":raise PermissionError("private")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/vincent_single_addition.py").is_file())
    metrics["stage"]="SOURCE_BINDING"
    for name,expected in SOURCE_PINS.items():
        p=root/name
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):raise ValueError("source path")
        b=p.read_bytes()
        if hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()!=expected:raise ValueError("source pin")
    p=root/"experiments/vincent_single_addition.py"
    if hashlib.sha256(p.read_bytes()).hexdigest()!=RUNTIME_SHA:raise ValueError("runtime pin")
    metrics["source_files_verified"]=len(SOURCE_PINS)+1
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import private
    private()
    from experiments.v9b_round7_pilot.runtime import preflight
    metrics["stage"]="CPU_PREFLIGHT"
    metrics["cpu_threads"]=preflight()
    if metrics["cpu_threads"]!=4:raise ValueError("four CPU threads required")
    from experiments.vincent_single_addition import run
    status=run(root,guard,metrics,"B")
except Exception as e:
    status="VINCENT_B_SINGLE_ADDITION_HOLD_"+metrics["stage"]+"_"+type(e).__name__
metrics.update(elapsed_s=time.monotonic()-start,peak_rss_bytes=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
