# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Actual full FP32 native continuation; no durable or remote transfer.
One bounded private CPU session, two fresh processes. No acceptance, protected
data training, provider storage write, promotion or persistent candidate."""
import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
PINS={"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_engine/bench.py":"613fe118103d1e1a8137a3b1533f806a7abbefdb","experiments/v9b_engine/check_results.py":"9e722ff9a74f1d6e29ea8fe8409f1db5615a78f2","experiments/v9b_engine/checkpoint.py":"85638d969674011daa047a3fe00fbfefe9402279","experiments/v9b_engine/composition.py":"4fd9b664c7fe26a24f576401512db094f39af80a","experiments/v9b_engine/coverage.py":"67e9554fd0b78b266924a9ac0b8a691faf8f5e81","experiments/v9b_engine/durable_fit.py":"db8b0cb224c7777a2c71520bcc5f5f3b422fc5c2","experiments/v9b_engine/fit.py":"503c6d6c8f7e0472c6f2a446a985e11e5a2af09b","experiments/v9b_engine/numerics.py":"e9275c32659396a10b3bbbe439f1a689589d1719","experiments/v9b_engine/objective.py":"f88663b72e49f1ea7a2fe22b16da19fd934f81da","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/profile.py":"51241677ab88de1a3d97974c6153db2047467938","experiments/v9b_engine/recover.py":"5104ed1469c6fb104e258a86a18ae66996b56ef6","experiments/v9b_engine/remat.py":"eaf267c2ab273434e893786e324772934251bf70","experiments/v9b_engine/reproduce.py":"6ae3b3199a6bec988edbcfa244043ca81801dc6f","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_engine/schedule_study.py":"0f06bb170e6d3a2eb99b7db1e42782162f653b36","experiments/v9b_engine/tests.py":"4396be076c1697d2bbb9bc0bf4724450272e83c4","experiments/v9b_engine/train.py":"178e68d8e3e4f93f237cbc107c599ff15fdde855","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","experiments/v9b_engine/workspace.py":"0c44d14c7a94993ebcfa28d1a773d59ea374ede4","experiments/v9b_next/requirements.lock":"2473160852fc3d304c1e2b9b8d0e30a44a9c4c93","experiments/v9b_r3/cpu_inference_acceleration.py":"68a8d6e3fcabfda535ac795271ee0d0f0b37b091","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_r3/frozen_parent_diagnostic.py":"8db5828af4674512842d912d93e17773333c4a7e","experiments/v9b_r3/round45_data_boundary.py":"5206358c4a78deff0ee798909cf5103406006b03","experiments/v9b_round5/curriculum.py":"3b77f8cdeaaafe3f95c11a15d199b9f1c641b2cb","experiments/v9b_round5/hardware.py":"360b916737c384b1a5d8c9957a53eabaf7d33a4a","experiments/v9b_round5/learning.py":"a62fcc3789f523866bf31880419fe5d4291417f5","experiments/v9b_round5/scope.py":"2ed02479b8c03007642ed705c403cd0b432a25e8","experiments/v9b_round6/data.py":"3a683bff04acc95597326f2935fdafae872b5753","experiments/v9b_round6/lineage.py":"e96d75b6fa25de729b31974527f69604f72fe0ea","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_disposable/design.py":"3b216a530bcf67beb71320f2ca6819d549c64fad","experiments/v9b_round7_foundation/design.py":"199a7808bfcd91cfa0883e08d194864e665da031","experiments/v9b_round7_foundation_next/rates.py":"2c5b9bee0258e4a3729ef311b0e3b325e981ce48","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","experiments/v9b_round7_pilot/native-reference-pins.json":"bec06b630c3d070d0015869ad65f4619ec076e5a","experiments/v9b_round7_pilot/round8_adapter.py":"c6f58ce8dff1e299b8adba65732b80a22a4fed30","experiments/v9b_round7_pilot/runtime.py":"d66875ea8f1a46c23beb68f235757d4a1131ff16","experiments/v9b_round7_pilot/source-inventory.json":"010fb36bdd4027a6d98f09116a7f55f7d5ecb9d0","experiments/v9b_round7_pilot/source_stage.py":"3e6509027ea578ee5e4ba6c47f2de14376f1bc55","experiments/v9b_round7_rate_actual/selection.py":"58312394804e3af73a4cb2ade65be5e69c2205a3","experiments/v9b_round7_readonly/source.py":"28a04c6f194677303269616f3e00cf9428f09aa0","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/vincent_b/__init__.py":"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391","experiments/vincent_b/block_adam.py":"8cc730eb745390ddd6d89bc3111d3e503e7b0325","experiments/vincent_b/checkpoint.py":"9d003bd41e72acd76c3fec5f9ab3bb548a6a187d","experiments/vincent_b/convert.py":"35e4462abb0039e3e9ee480b8e008540f87e1497","experiments/vincent_b/inventory.py":"bd5dab2d72475a6df4a2542aa8c08b7961592cd7","experiments/vincent_b/learning.py":"adec73b760008c431ccdf2188ad82a46ad078556","experiments/vincent_b/parity_recovery.py":"b771007b61721ec7362168a15ec85760b7d0576f","experiments/vincent_b/stream.py":"e4df35a44c1f242b0acfd959a2942fb8994b23f4","experiments/vincent_unified/content_decode.py":"15e7cbb96a38459331138256a3934c0b376d03bf","experiments/vincent_unified/content_history.py":"6458f457f5dc318b4040f10f42d31eb65893408b","experiments/vincent_unified/decision.py":"b11f64256f16910cc0470542144937c888b56112","experiments/vincent_unified/engine.py":"e583306b58d88be786e864f03521d89759ab47cf","experiments/vincent_unified/latent_memory.py":"258faa2fdca4cac789815e2f4bc2b7d44ac3be1a","experiments/vincent_unified/mode_contract.py":"84dffe312c1a5307c7659e846a5df4f4500be055","experiments/vincent_unified/native_journal.py":"ae8b7c81a1aebea7a47e3b1980af5d48748a87be","experiments/vincent_unified/omission.py":"7c749ac6e06575dc575e9b51b9ca16a5a0312a29","experiments/vincent_unified/rng_custody.py":"e7c6a582e4229f440e97dc040ca8db8caf6657f1","experiments/vincent_unified/segmented_journal.py":"af27210554779f56a235c4edfbd5f5d8d2499688","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/fusion_research/__init__.py":"2caacd4bb469226cd6f64f2be518a76320256942","vincent/fusion_research/quant_adapters.py":"1f8b36ac64f726dab2c71d26413c681e90673eb7","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/expanded_fusion.py":"4a9e863115766f34bdee95b14a821bebe194781d","vincent/neural_fusion/kimi_situ_expansion.py":"039f12bd30107ce2cf9cc460a9b199f0603abeda","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/structured_split_receipt_2026-12-13.json":"0bea6c754f5c2b055f2e4784d53a58a0f893f17f","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"9ce43296bc5aed2079195f5cfa48e44a90f42937","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f","verification/full_state_local.py":"3392a56c7af769225c0b85e4a9969c56beb5d4cf"}
start=time.monotonic();deadline=start+2100
metrics=dict(actual_model=False,optimizer_steps=0,remote_bytes_written=0,stage="PRIVATE_BOUNDARY",
    persistent_candidate=False,acceptance_opened=False,scientific_admission=False,
    synthetic_stress_only=True,quality_claim_allowed=False,promotion_allowed=False)
before=None

def require(ok,msg):
    if not ok:raise ValueError(msg)

try:
    require(os.getenv("GITHUB_ACTIONS")!="true" and os.getenv("VINCENT_CPU_PROFILE")!="github-public",
            "private admission required")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"verification/full_state_local.py").is_file())
    metrics["stage"]="SOURCE_BINDING"
    for name,expected in PINS.items():
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()),"source path")
        b=p.read_bytes()
        require(hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,
                            usedforsecurity=False).hexdigest()==expected,"source binding")
    metrics["source_files_verified"]=len(PINS)
    # Local-only training binding has the reviewed source bundle ID; provider
    # receipt separately binds the exact immutable entry commit and CI.
    source_binding=hashlib.sha1(json.dumps(PINS,sort_keys=True).encode(),usedforsecurity=False).hexdigest()
    sys.path.insert(0,str(root))
    from experiments.v9b_round7_pilot.admit import private,VOLUME
    from bridge.private_v9b_bundle import inventory
    private()
    before=inventory(VOLUME);require(len(before)==16,"parent inventory")
    phases=[]
    with tempfile.TemporaryDirectory(prefix="vincent-full-local-",dir="/tmp") as tmp:
        for phase,success in (("reference","FULL_LOCAL_REFERENCE_COMPLETE"),
                              ("restore","FULL_LOCAL_CONTINUATION_COMPLETE")):
            metrics["stage"]=phase.upper()
            remaining=deadline-time.monotonic()
            require(remaining>60,"session budget")
            subprocess.run([sys.executable,"-m","verification.full_state_local",tmp,phase,
                            source_binding,str(deadline)],cwd=root,check=True,timeout=remaining,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            f=Path(tmp)/(phase+".json")
            require(f.is_file() and not f.is_symlink() and f.stat().st_size<1024**2,"bounded child receipt")
            child=json.loads(f.read_text())
            # No fingerprints, token IDs, model or optimizer bytes, or RNG
            # states are exported from ephemeral scratch.
            public={k:v for k,v in child.items() if k not in ("private_comparison","binding")}
            phases.append(public)
            metrics["phases"]=phases
            metrics["optimizer_steps"]=sum(p["optimizer_steps"] for p in phases)
            metrics["actual_model"]=any(p["actual_model"] for p in phases)
            require(child["status"]==success,"native child HOLD")
        metrics["stage"]="COMPLETE"
        metrics["checkpoint_bytes"]=phases[0]["checkpoint_bytes"]
        metrics["checkpoint_shards"]=phases[0]["checkpoint_shards"]
        metrics["full_parameters"]=phases[0]["full_parameters"]
        metrics["logical_tensors"]=phases[0]["logical_tensors"]
        metrics["weights_moments_clocks_rng_exact"]=all(phases[1][k+"_exact"]
               for k in ("weights","moments","counts","rng"))
        metrics["next_update_exact"]=phases[1]["next_update_exact"] and phases[1]["continued_state_exact"]
        metrics["peak_child_rss_bytes"]=max(p["peak_rss_bytes"] for p in phases)
        require(metrics["weights_moments_clocks_rng_exact"] and metrics["next_update_exact"]
                and all(p["parent_unchanged"] for p in phases),"native continuation")
    status="UNIFIED_FULL_LOCAL_ACTUAL_CONTINUATION_COMPLETE"
except Exception as exc:
    status="UNIFIED_FULL_LOCAL_HOLD_"+metrics["stage"]+"_"+type(exc).__name__
finally:
    if before is not None:
        try:metrics["parent_unchanged"]=inventory(VOLUME)==before
        except Exception:metrics["parent_unchanged"]=False
        if not metrics["parent_unchanged"]:status="UNIFIED_FULL_LOCAL_HOLD_PARENT"
metrics.update(elapsed_s=time.monotonic()-start,
               peak_rss_bytes=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)*1024)
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",
    quality_claim_allowed=False,promotion_allowed=False,
    quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
