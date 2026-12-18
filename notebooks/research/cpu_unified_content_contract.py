# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Candidate actual-V9B readout engineering contract; zero optimizer updates.
The hourly research owner must reconcile the already-reviewed decision probe
and explicitly admit this distinct workload. No source review implies execution
approval. Never run in public Actions or use this as an intelligence result.
"""
import hashlib,json,os,resource,sys,time
from pathlib import Path
SOURCE_PINS={"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/remat.py":"eaf267c2ab273434e893786e324772934251bf70","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_engine/train.py":"178e68d8e3e4f93f237cbc107c599ff15fdde855","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","experiments/v9b_r3/cpu_inference_acceleration.py":"68a8d6e3fcabfda535ac795271ee0d0f0b37b091","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_r3/frozen_parent_diagnostic.py":"8db5828af4674512842d912d93e17773333c4a7e","experiments/v9b_r3/round45_data_boundary.py":"5206358c4a78deff0ee798909cf5103406006b03","experiments/v9b_round5/curriculum.py":"3b77f8cdeaaafe3f95c11a15d199b9f1c641b2cb","experiments/v9b_round5/hardware.py":"360b916737c384b1a5d8c9957a53eabaf7d33a4a","experiments/v9b_round5/learning.py":"a62fcc3789f523866bf31880419fe5d4291417f5","experiments/v9b_round5/scope.py":"2ed02479b8c03007642ed705c403cd0b432a25e8","experiments/v9b_round6/data.py":"3a683bff04acc95597326f2935fdafae872b5753","experiments/v9b_round6/lineage.py":"e96d75b6fa25de729b31974527f69604f72fe0ea","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_disposable/design.py":"3b216a530bcf67beb71320f2ca6819d549c64fad","experiments/v9b_round7_foundation/design.py":"199a7808bfcd91cfa0883e08d194864e665da031","experiments/v9b_round7_foundation_next/rates.py":"2c5b9bee0258e4a3729ef311b0e3b325e981ce48","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/native-reference-pins.json":"bec06b630c3d070d0015869ad65f4619ec076e5a","experiments/v9b_round7_pilot/round8_adapter.py":"c6f58ce8dff1e299b8adba65732b80a22a4fed30","experiments/v9b_round7_pilot/runtime.py":"d66875ea8f1a46c23beb68f235757d4a1131ff16","experiments/v9b_round7_pilot/source-inventory.json":"010fb36bdd4027a6d98f09116a7f55f7d5ecb9d0","experiments/v9b_round7_pilot/source_stage.py":"3e6509027ea578ee5e4ba6c47f2de14376f1bc55","experiments/v9b_round7_rate_actual/selection.py":"58312394804e3af73a4cb2ade65be5e69c2205a3","experiments/v9b_round7_readonly/source.py":"28a04c6f194677303269616f3e00cf9428f09aa0","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/expanded_fusion.py":"4a9e863115766f34bdee95b14a821bebe194781d","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/structured_split_receipt_2026-12-13.json":"0bea6c754f5c2b055f2e4784d53a58a0f893f17f","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"9ce43296bc5aed2079195f5cfa48e44a90f42937","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f","experiments/vincent_unified/decision.py":"b11f64256f16910cc0470542144937c888b56112","experiments/vincent_unified/omission.py":"7c749ac6e06575dc575e9b51b9ca16a5a0312a29","experiments/vincent_unified/content_history.py":"6458f457f5dc318b4040f10f42d31eb65893408b","experiments/vincent_unified/content_decode.py":"15e7cbb96a38459331138256a3934c0b376d03bf","experiments/vincent_unified/latent_memory.py":"258faa2fdca4cac789815e2f4bc2b7d44ac3be1a","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","vincent/neural_fusion/kimi_situ_expansion.py":"039f12bd30107ce2cf9cc460a9b199f0603abeda","vincent/fusion_research/quant_adapters.py":"1f8b36ac64f726dab2c71d26413c681e90673eb7","experiments/v9b_next/requirements.lock":"2473160852fc3d304c1e2b9b8d0e30a44a9c4c93","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/fusion_research/__init__.py":"2caacd4bb469226cd6f64f2be518a76320256942"}
start=time.monotonic()
metrics=dict(actual_model=False,optimizer_steps=0,stage="PRIVATE_BOUNDARY",
             promotion_allowed=False,acceptance_opened=False,persistent_candidate=False,
             quality_claim_allowed=False)
def guard():
    if time.monotonic()-start>2100:raise TimeoutError("application bound")

def same(a,b):
    return torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                       b.detach().contiguous().reshape(-1).view(torch.uint8))

try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise PermissionError("private")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/"experiments/vincent_unified/content_history.py").is_file())
    metrics["stage"]="SOURCE_BINDING"
    for name,expected in SOURCE_PINS.items():
        p=root/name
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("source path")
        b=p.read_bytes()
        if hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()!=expected:
            raise ValueError("source pin")
    metrics["source_files_verified"]=len(SOURCE_PINS)
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import private,VOLUME,require
    private()
    from experiments.v9b_round7_pilot.runtime import preflight
    metrics["stage"]="CPU_PREFLIGHT"
    metrics["cpu_threads"]=preflight()
    require(metrics["cpu_threads"]==4,"four CPU threads required")
    import torch
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.workload import stress,tensors
    from bridge.private_v9b_bundle import inventory,PARENT
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from experiments.vincent_unified.content_history import attach_content
    from experiments.vincent_unified.content_decode import audited_generate
    before=inventory(VOLUME)
    require(len(before)==16,"original inventory")
    try:
        metrics["stage"]="PARENT"
        guard()
        require(available_memory()>=6*1024**3,"restore capacity")
        t=time.monotonic()
        m,_,_=restore_expanded_checkpoint(VOLUME/PARENT)
        m.eval()
        require(len(m.peer_ids)==27 and sum(len(p.blocks) for _,p in m.iter_peers() if isinstance(p,PeerBlockBank))==56
                and len(list(m.parameters()))==395 and sum(p.numel() for p in m.parameters())==73586059
                and len(list(m.buffers()))==256,"immutable parent topology")
        metrics.update(actual_model=True,parent_banks=27,parent_blocks=56,restore_s=time.monotonic()-t)
        old=tensors(m.state_dict().items())
        x,y=stress(1,12)
        with torch.no_grad():
            metrics["stage"]="NATIVE_ZERO_IDENTITY"
            guard()
            ref=m(x,labels=y)
            torch.manual_seed(261218)
            module=attach_content(m,rank=32);module.eval()
            for enabled in (False,True):
                out=m(x,labels=y,memory_enabled=enabled)
                require(all(same(out[k],ref[k]) for k in ("hidden","logits","loss","ce_loss","aux_loss"))
                        and out["routing_weights"]==ref["routing_weights"],"parent identity")
            metrics.update(disabled_bitwise=True,initial_enabled_bitwise=True,
                extension_parameters=sum(p.numel() for p in module.parameters()))
            # A deliberately nontrained projection only exercises the augmented
            # decoder and cache. No generated-answer quality score is computed.
            module.output.weight.normal_(std=.01)
            require(not same(m(x,memory_enabled=True)["logits"],ref["logits"]),"inactive extension")
            metrics["stage"]="CACHED_TOKEN_AUDIT"
            proofs=[]
            for width in (8,12):
                guard()
                require(available_memory()>=1024**3,"live memory")
                _,receipt=audited_generate(m,x[:,:width],steps=4)
                proofs.append(dict(prefix=width,**receipt))
            metrics["native_cache_contract"]=proofs
            metrics["audited_tokens"]=8
            require(tensors((n,p) for n,p in m.state_dict().items() if not n.startswith("unified_memory."))==old,
                    "native parent mutation")
        metrics["stage"]="COMPLETE"
        status="UNIFIED_CONTENT_ACTUAL_ENGINEERING_COMPLETE"
    finally:
        metrics["parent_unchanged"]=inventory(VOLUME)==before
        require(metrics["parent_unchanged"],"parent inventory drift")
except Exception as e:
    status="UNIFIED_CONTENT_HOLD_"+metrics["stage"]+"_"+type(e).__name__
metrics.update(elapsed_s=time.monotonic()-start,peak_rss_bytes=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",quality_claim_allowed=False,promotion_allowed=False,quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
