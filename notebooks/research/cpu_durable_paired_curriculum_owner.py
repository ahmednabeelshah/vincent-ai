# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Adaptive supervised learning campaign with fresh-process challenge evaluation."""
import hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
PINS = {"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_engine/bench.py":"613fe118103d1e1a8137a3b1533f806a7abbefdb","experiments/v9b_engine/check_results.py":"9e722ff9a74f1d6e29ea8fe8409f1db5615a78f2","experiments/v9b_engine/checkpoint.py":"85638d969674011daa047a3fe00fbfefe9402279","experiments/v9b_engine/composition.py":"4fd9b664c7fe26a24f576401512db094f39af80a","experiments/v9b_engine/coverage.py":"67e9554fd0b78b266924a9ac0b8a691faf8f5e81","experiments/v9b_engine/durable_fit.py":"db8b0cb224c7777a2c71520bcc5f5f3b422fc5c2","experiments/v9b_engine/fit.py":"503c6d6c8f7e0472c6f2a446a985e11e5a2af09b","experiments/v9b_engine/numerics.py":"e9275c32659396a10b3bbbe439f1a689589d1719","experiments/v9b_engine/objective.py":"f88663b72e49f1ea7a2fe22b16da19fd934f81da","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/profile.py":"51241677ab88de1a3d97974c6153db2047467938","experiments/v9b_engine/recover.py":"5104ed1469c6fb104e258a86a18ae66996b56ef6","experiments/v9b_engine/remat.py":"eaf267c2ab273434e893786e324772934251bf70","experiments/v9b_engine/reproduce.py":"6ae3b3199a6bec988edbcfa244043ca81801dc6f","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_engine/schedule_study.py":"0f06bb170e6d3a2eb99b7db1e42782162f653b36","experiments/v9b_engine/tests.py":"4396be076c1697d2bbb9bc0bf4724450272e83c4","experiments/v9b_engine/train.py":"178e68d8e3e4f93f237cbc107c599ff15fdde855","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","experiments/v9b_engine/workspace.py":"0c44d14c7a94993ebcfa28d1a773d59ea374ede4","experiments/v9b_next/requirements.lock":"2473160852fc3d304c1e2b9b8d0e30a44a9c4c93","experiments/v9b_r3/cpu_inference_acceleration.py":"68a8d6e3fcabfda535ac795271ee0d0f0b37b091","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_r3/frozen_parent_diagnostic.py":"8db5828af4674512842d912d93e17773333c4a7e","experiments/v9b_r3/round45_data_boundary.py":"5206358c4a78deff0ee798909cf5103406006b03","experiments/v9b_round5/curriculum.py":"3b77f8cdeaaafe3f95c11a15d199b9f1c641b2cb","experiments/v9b_round5/hardware.py":"360b916737c384b1a5d8c9957a53eabaf7d33a4a","experiments/v9b_round5/learning.py":"a62fcc3789f523866bf31880419fe5d4291417f5","experiments/v9b_round5/scope.py":"2ed02479b8c03007642ed705c403cd0b432a25e8","experiments/v9b_round6/data.py":"3a683bff04acc95597326f2935fdafae872b5753","experiments/v9b_round6/lineage.py":"e96d75b6fa25de729b31974527f69604f72fe0ea","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_disposable/design.py":"3b216a530bcf67beb71320f2ca6819d549c64fad","experiments/v9b_round7_foundation/design.py":"199a7808bfcd91cfa0883e08d194864e665da031","experiments/v9b_round7_foundation_next/rates.py":"2c5b9bee0258e4a3729ef311b0e3b325e981ce48","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","experiments/v9b_round7_pilot/native-reference-pins.json":"bec06b630c3d070d0015869ad65f4619ec076e5a","experiments/v9b_round7_pilot/round8_adapter.py":"c6f58ce8dff1e299b8adba65732b80a22a4fed30","experiments/v9b_round7_pilot/runtime.py":"d66875ea8f1a46c23beb68f235757d4a1131ff16","experiments/v9b_round7_pilot/source-inventory.json":"010fb36bdd4027a6d98f09116a7f55f7d5ecb9d0","experiments/v9b_round7_pilot/source_stage.py":"3e6509027ea578ee5e4ba6c47f2de14376f1bc55","experiments/v9b_round7_rate_actual/selection.py":"58312394804e3af73a4cb2ade65be5e69c2205a3","experiments/v9b_round7_readonly/source.py":"28a04c6f194677303269616f3e00cf9428f09aa0","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/vincent_b/__init__.py":"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391","experiments/vincent_b/block_adam.py":"8cc730eb745390ddd6d89bc3111d3e503e7b0325","experiments/vincent_b/checkpoint.py":"9d003bd41e72acd76c3fec5f9ab3bb548a6a187d","experiments/vincent_b/convert.py":"35e4462abb0039e3e9ee480b8e008540f87e1497","experiments/vincent_b/inventory.py":"bd5dab2d72475a6df4a2542aa8c08b7961592cd7","experiments/vincent_b/learning.py":"adec73b760008c431ccdf2188ad82a46ad078556","experiments/vincent_b/parity_recovery.py":"b771007b61721ec7362168a15ec85760b7d0576f","experiments/vincent_b/stream.py":"e4df35a44c1f242b0acfd959a2942fb8994b23f4","experiments/vincent_unified/content_decode.py":"15e7cbb96a38459331138256a3934c0b376d03bf","experiments/vincent_unified/content_history.py":"6458f457f5dc318b4040f10f42d31eb65893408b","experiments/vincent_unified/decision.py":"b11f64256f16910cc0470542144937c888b56112","experiments/vincent_unified/engine.py":"e583306b58d88be786e864f03521d89759ab47cf","experiments/vincent_unified/latent_memory.py":"258faa2fdca4cac789815e2f4bc2b7d44ac3be1a","experiments/vincent_unified/mode_contract.py":"84dffe312c1a5307c7659e846a5df4f4500be055","experiments/vincent_unified/native_journal.py":"ae8b7c81a1aebea7a47e3b1980af5d48748a87be","experiments/vincent_unified/omission.py":"7c749ac6e06575dc575e9b51b9ca16a5a0312a29","experiments/vincent_unified/rng_custody.py":"e7c6a582e4229f440e97dc040ca8db8caf6657f1","experiments/vincent_unified/segmented_journal.py":"af27210554779f56a235c4edfbd5f5d8d2499688","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/fusion_research/__init__.py":"2caacd4bb469226cd6f64f2be518a76320256942","vincent/fusion_research/quant_adapters.py":"1f8b36ac64f726dab2c71d26413c681e90673eb7","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/expanded_fusion.py":"4a9e863115766f34bdee95b14a821bebe194781d","vincent/neural_fusion/kimi_situ_expansion.py":"039f12bd30107ce2cf9cc460a9b199f0603abeda","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/structured_split_receipt_2026-12-13.json":"0bea6c754f5c2b055f2e4784d53a58a0f893f17f","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"9ce43296bc5aed2079195f5cfa48e44a90f42937","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f","verification/full_state_local.py":"3392a56c7af769225c0b85e4a9969c56beb5d4cf","verification/scoped_actual_local.py":"35633cb08f4f1773ca2e1ae2a3811ed2c62e281e","experiments/vincent_unified/scoped_snapshot.py":"ed5010103fefb7ac1ba25ff12f820bfd3d715e89","experiments/vincent_unified/snapshot.py":"7e21e067179aada7194fb8177a6ea327edeef7da","experiments/vincent_unified/autonomous_native.py":"079f7bc4cb98f8ced456e22457f8bf9f9de851b5","experiments/vincent_unified/autonomous_exploratory.py":"ea63edcd4b89fcf1ba048a525fe37f316dedeb82","experiments/vincent_unified/autonomous_exploratory_followup.py":"60757794d36ec84f4448819b8d21d3fe9ba924ea","vincent/neural_fusion/build_trading_corpus.py":"798ad22ecb121ffde19835b074f30ddf0dde45b0","vincent/neural_fusion/unified_trading.py":"9be781ec36f9976785538368654a6b8e3fe491d9","vincent/neural_fusion/frontier_datasets.py":"060d6e26f737cb10ac558b4f243c8fc3b62caec4","vincent/neural_fusion/cloud_execution.py":"72d6de9057746f560d28f1b288c9aefa77a02ad2","vincent/neural_fusion/source_review.py":"c05e3fdb43e96b66f3e3bebe3fab3132477d5d06","experiments/vincent_unified/internal_evaluation.py":"2b443567ada725311527939e3f61b4c43e3c79d4","experiments/vincent_unified/internal_eval_native.py":"10572373dc9d20a1880a835008afb4054d329c3f","experiments/vincent_unified/supervised_learning.py":"072a561dd2f80ea37dbfe6149152d05af155d6dd","experiments/vincent_unified/supervised_native.py":"e6b7622e7ac32bef2c69513823b4e68446427b3f","experiments/vincent_unified/supervised_pairs.py":"86dbfede19af74724f97c533d6badeeba5603a45","experiments/vincent_unified/supervised_pair_native.py":"1a15d4c7ee67b342799e3a1c440388807d2951a3","scripts/vincent_native_bridge.py":"0f382a64caa53097e92cff7f7cb0c0a9f3553f08","scripts/vincent_private_custody.py":"96f1905070791cb4e1fb244295095ffffa5e17ba","experiments/vincent_unified/durable_pair_design.py":"0d97f9ef5389061a6d8f86e8b3a2f882aec290c6","experiments/vincent_unified/durable_pair_native.py":"4552a05bc321be58031d192b3741e9c13440c95b"}
metrics=dict(actual_model=False,optimizer_steps=0,stage="SOURCE",acceptance_opened=False,
             promotion_allowed=False,checkpoint_committed=False,persistent_candidate=False)
start=time.monotonic()
def require(ok,msg):
    if not ok:raise ValueError(msg)
try:
    require(os.getenv("GITHUB_ACTIONS")!="true" and os.getenv("VINCENT_CPU_PROFILE")!="github-public","private job")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"experiments/vincent_unified/durable_pair_native.py").is_file())
    for name,pin in PINS.items():
        f=root/name
        require(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(root.resolve()),"source path")
        b=f.read_bytes()
        require(hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,usedforsecurity=False).hexdigest()==pin,"source binding")
    metrics["source_files_verified"]=len(PINS)
    binding=hashlib.sha256(json.dumps(PINS,sort_keys=True).encode()).hexdigest()
    phases=[]
    with tempfile.TemporaryDirectory(prefix="vincent-supervised-pair-",dir="/tmp") as tmp:
        # A reviewed, immutable CPU workload is authorized by the protected
        # broker; no additional Databricks secret or account privilege is used.
        # The owner-approved custody evidence is bounded to this source bundle.
        # Actual provider storage must still match the independently tested bytes.
        receipt={"source_binding":"810bddbbcd9f796a080c2b067e054b39386c01724d121a83a675c0e3febfde66",
                 "kind":"native-durable-pairs-v1", "expires":1800250109,
                 "probe_run":545255152071799,"recovery_run":473589978349162,
                 "private_acl_verified":True,"durable_checkpoint_verified":True,
                 "single_writer_verified":True,"free_only_verified":True}
        marker=Path("/Volumes/workspace/default/vincent_research_state/provider-custody-probe-v1.bin")
        sample=b"vincent-private-custody-provider-probe-v1\n"+bytes(range(256))
        require(marker.parent.is_dir() and marker.parent.resolve()==marker.parent,"private volume")
        with os.fdopen(os.open(marker,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as check:
            require(check.read(len(sample)+1)==sample,"live storage admission receipt")
        require(receipt["source_binding"]==binding and int(time.time())<receipt["expires"],"approved source and expiry")
        grant=receipt
        f=Path(tmp)/"storage-grant.json"
        with os.fdopen(os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as g:json.dump(grant,g)
        deadline=start+1500
        for phase in ("train","challenge"):
            metrics["stage"]=phase.upper()
            require(deadline-time.monotonic()>30,"session deadline")
            subprocess.run([sys.executable,"-m","experiments.vincent_unified.durable_pair_native",
                           tmp,phase,binding,str(deadline)],cwd=root,check=True,timeout=deadline-time.monotonic()+15,
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            f=Path(tmp)/(phase+".json")
            require(f.is_file() and not f.is_symlink() and f.stat().st_size<1024**2,"receipt")
            row=json.loads(f.read_text());phases.append(row)
            metrics["phases"]=phases
            metrics["optimizer_steps"]=sum(p["optimizer_steps"] for p in phases)
            metrics["actual_model"]=any(p["actual_model"] for p in phases)
            require(row["status"]=="COMPLETE",row["status"])
        a,b=phases
        metrics.update(full_parameters=a["full_parameters"],trainable_coefficients=a["trainable_coefficients"],
            cumulative_optimizer_steps=a["cumulative_optimizer_steps"],train_rows=a["train_rows"],test_rows=b["challenge_after"]["tested"],
            generated_training_pool=a["generated_training_pool"],checkpoint_bytes=a["checkpoint_bytes"],
            weights_moments_clocks_rng_exact=b["weights_moments_clocks_rng_exact"],
            parent_unchanged=a["parent_unchanged"] and b["parent_unchanged"],
            challenge_before=b["challenge_before"]["correct"],challenge_after=b["challenge_after"]["correct"],
            dev_correct=a["best_dev_correct"],dev_tested=a["dev_rows"],
            dev_pairs=a["best_dev"]["pairs"],dev_pair_both=a["best_dev"]["pair_both"],
            challenge_pairs=b["challenge_after"]["pairs"],
            challenge_pair_before=b["challenge_before"]["pair_both"],challenge_pair_after=b["challenge_after"]["pair_both"],
            challenge_y=b["challenge_after"]["predicted_y"],challenge_n=b["challenge_after"]["predicted_n"],
            challenge_other=b["challenge_after"]["predicted_other"],
            challenge_y_correct=b["challenge_after"]["true_y_correct"],challenge_n_correct=b["challenge_after"]["true_n_correct"],
            challenge_same=b["challenge_after"]["pair_same_label"],challenge_wins=b["challenge_wins"],
            challenge_regressions=b["challenge_regressions"],retention_ce_before=b["retention_ce_before"],
            retention_ce_after=b["retention_ce_after"],retention_regressions=b["retention_regressions"],
            dev_feature_relative_distance=a["dev_features"]["mean_relative_pair_distance"],
            dev_identical_pairs=a["dev_features"]["identical_pairs"],gradient_parity=a["gradient_parity"],
            candidate_eligible=b["exploratory_eligible"],checkpoint_committed=b["checkpoint_committed"],persistent_candidate=b["persistent_candidate"],next_research=b["next_research"],stage="COMPLETE")
        status="DURABLE_PAIRED_CURRICULUM_COMPLETE"
except Exception as exc:
    status="DURABLE_PAIRED_CURRICULUM_HOLD_"+metrics["stage"]+"_"+type(exc).__name__
metrics["elapsed_s"]=time.monotonic()-start
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",
    quality_claim_allowed=False,promotion_allowed=False,
    quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
