# Databricks notebook source
# Stage II: private actual-checkpoint folded inference comparison.
# Reuses the established restore_expanded_checkpoint loader and private CPU admission path.
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
# COMMAND ----------
# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0
# COMMAND ----------
dbutils.library.restartPython()
# COMMAND ----------
"""Run the read-only actual-checkpoint folded-inference child in the authorized CPU workload.

Only aggregate metrics leave the isolated child. No checkpoint bytes, prompts, generated
text, credentials, or model tensors are written to GitHub or the checkpoint volume.
"""
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PINS = {
    "experiments/v9b_r3/prototype/vfold_gemm.c": "a7561a45ff6c9f3b7b5971296250c18c225d8723",
    "experiments/v9b_r3/prototype/vfold_gemm.h": "ed46334eed93a91320a1ef53e51994453cc95346",
    "bridge/private_v9b_bundle.py": "2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4",
    "experiments/v9b_engine/__init__.py": "ed8f22ce85dc472bfda368b9174912d0a16035f7",
    "experiments/v9b_engine/resources.py": "e7d6cb7f1cc3de06b197536e09b62715bf686f8b",
    "experiments/v9b_r3/cpu_runtime.py": "d7a8237ebcd4a11da5a5abefc651ef1d40607d3a",
    "experiments/v9b_round7_complete/__init__.py": "ebaec5fbb6255e1d9b929301b7fb3e199c208923",
    "experiments/v9b_round7_complete/audit.py": "ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690",
    "experiments/v9b_round7_complete/semantics.py": "71512c4c69e41c01b24050cc1dd800c1df91f7b2",
    "experiments/v9b_round7_learning/__init__.py": "db29f31580f44861eb4c565bef886f2c77a621cc",
    "experiments/v9b_round7_learning/semantic.py": "9c4e4f7862b1add298299bb7d1c8ce8b75551479",
    "experiments/v9b_round7_origin/__init__.py": "8aed73f2cc5f02b224b364244157f2f92ed65269",
    "experiments/v9b_round7_origin/admission.py": "d0259b8f1c5a04717cd5f454cc9d315269b2f0b2",
    "experiments/v9b_round7_origin/legacy/__init__.py": "0be7fc2a2825d0351f80e50e4b3598b09c566879",
    "experiments/v9b_round7_origin/legacy/common.py": "e398abb25f5298448e310c1a78e4ca58057ee625",
    "experiments/v9b_round7_origin/legacy/core.py": "b3f1828e9a8f5c2e413db5bc46eed847f193c856",
    "experiments/v9b_round7_origin/legacy/funding.py": "5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf",
    "experiments/v9b_round7_origin/legacy/margin.py": "34ca4473c6ecefc9eb93c8f80236edc5d6eb7727",
    "experiments/v9b_round7_origin/legacy/micro.py": "1c64c1a13f449e5d078fa05244cfd3eda154844d",
    "experiments/v9b_round7_origin/legacy/pnl.py": "e23c21bc8336e423988b59e1752df4c1ecae769d",
    "experiments/v9b_round7_origin/legacy/research.py": "04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943",
    "experiments/v9b_round7_origin/legacy/risk.py": "fed66ab8e04cb896d073889739d25b4967c6e03b",
    "experiments/v9b_round7_origin/legacy/rupaiyya_ref.py": "3f1a25aed4242f9a401ccfa40f70923f24f5b8d2",
    "experiments/v9b_round7_origin/legacy/scanner.py": "dceb4636042a04e84fb7fd49686e1122aecb2e03",
    "experiments/v9b_round7_origin/legacy/sizing.py": "4575e3f9ff8609e71d9f2c100413b9db16296538",
    "experiments/v9b_round7_origin/reconstruct.py": "e777686358f92fb4f23dbe1da52bdc06fc89f055",
    "experiments/v9b_round7_pilot/__init__.py": "0b23ab671387711e42b166c9ea62e3dfb515507e",
    "experiments/v9b_round7_pilot/admit.py": "e8c8e1f8a8abca6255419bb6b9ea984d69875744",
    "experiments/v9b_round7_pilot/data.py": "a1abf9a2e495f8cbb6d6a0f81ee85cb960207127",
    "experiments/v9b_round7_pilot/runtime.py": "375440bb848d6e9d3deec6bf2dc3e2e1fa0cb126",
    "experiments/v9b_round7_revision/__init__.py": "a226bcbc5ccb6f394660421db3ede3e2d03dc5db",
    "experiments/v9b_round7_revision/source_join.py": "30f7ffca454e1ec42a652f3c12c4dea5b6381825",
    "experiments/vincent_unified/unified_native.py": "9899648ed7c1ebbdb8e12336846d0a8459e4bc5f",
    "experiments/vincent_unified/unified_native_child.py": "5e374899a2312f8194da300bf6a44d9e5c22133d",
    "vincent/__init__.py": "17aa62329698f635aa0975b1b969ea6e03b7a30a",
    "vincent/learning_core/__init__.py": "354fc5fbcc6c0920aaa8631c4a273ff2d2e39ac7",
    "vincent/learning_core/cycle.py": "1843c731a4079dcfeb9bd71448de83e16e82897a",
    "vincent/learning_core/encoding.py": "99de3e44aaaa846d42294774d65b730bd9193250",
    "vincent/learning_core/tasks.py": "e41349543b19e155174cb9a99f40a5780ae7c892",
    "vincent/learning_core/train.py": "55c26d862d601a89d770e954f16d9c895fd4636b",
    "vincent/neural_fusion/__init__.py": "3453e43f8c6a76bb31644d90b9c8f19b4a942e43",
    "vincent/neural_fusion/arithmetic_continuation.py": "2bb080e8e08fdb8ce3f4df53749232022540b8fe",
    "vincent/neural_fusion/build_trading_corpus.py": "798ad22ecb121ffde19835b074f30ddf0dde45b0",
    "vincent/neural_fusion/cloud_execution.py": "72d6de9057746f560d28f1b288c9aefa77a02ad2",
    "vincent/neural_fusion/expanded_fusion.py": "9c6968201eac03217f71cc98be235d1d0f061936",
    "vincent/neural_fusion/frontier_datasets.py": "67c437612276f3bd12d29474520bfd7aca82a430",
    "vincent/neural_fusion/fusion_architecture.py": "cbd1e9124cbad3ff15e7a34ff1b63f57d7e6da29",
    "vincent/neural_fusion/fusion_optimization.py": "f65a0325616f5b13e62906aa4a5409f48594fa19",
    "vincent/neural_fusion/paired_checkpoint_eval.py": "495cc45ef80216930edcd811817883169e6f072f",
    "vincent/neural_fusion/source_review.py": "c05e3fdb43e96b66f3e3bebe3fab3132477d5d06",
    "vincent/neural_fusion/structured_arithmetic.py": "a371731147b6397b98e8995eec4467fe6c615223",
    "vincent/neural_fusion/unified_trading.py": "9be781ec36f9976785538368654a6b8e3fe491d9",
    "vincent/neural_fusion/vincent_native/__init__.py": "058479ce881817a23957f6205532722c4ab3625a",
    "vincent/neural_fusion/vincent_native/alignment_and_compression.py": "7478ad55010a0709c64d992b6e810fbd67ca297f",
    "vincent/neural_fusion/vincent_native/architecture.py": "27ff7c16506f56218a2e4eeec3db3925bc2e824c",
    "vincent/neural_fusion/vincent_native/generated_references.py": "ba4765a2f8e118646a29dfecd28d54eb5a5aeda2",
    "vincent/neural_fusion/vincent_native/pilot_acceptance.py": "be13bb014f809e19b7207417ab9de294204292bc",
    "vincent/neural_fusion/vincent_native/tokenizer.py": "5ec874f16d40e32a61a50b8f7fbd28362657ff77",
    "vincent/neural_fusion/vincent_native/training_and_datasets.py": "8b0cb14f381dbc2622b0b372868e293f32e4dd8f",
    "experiments/v9b_r3/cpu_inference_acceleration.py": "99bfa2f18d0b8d10a8456b8b900387818aba5422",
    "vincent/neural_fusion/bridge_fold.py": "c52474b65dc1ade0792ac3e92f58c4912891551a",
    "experiments/v9b_r3/actual_checkpoint_fold_child.py": "f413c6b04a2470336b8535dd1c60aa3108741917"
}
CONFIG = {
    "max_len": 140,
    "max_seconds": 7200,
    "prompt_count": 50,
    "max_new_tokens": 64,
    "batch_size": 2,
}
TOKEN = "CPU_FOLD_VALIDATION"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git_blob_sha1(data):
    header = b"blob " + str(len(data)).encode("ascii") + bytes((0,))
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


started = time.monotonic()
metrics = {
    "status": TOKEN + "_PENDING",
    "actual_model": False,
    "quality_claim_allowed": False,
    "promotion_allowed": False,
    "optimizer_steps": 0,
    "checkpoint_writes": 0,
    "remote_bytes_written": 0,
    "config": CONFIG,
    "pinned_files": len(PINS),
}
try:
    root = next(
        p for p in (Path.cwd(), *Path.cwd().parents)
        if (p / "bridge/private_v9b_bundle.py").is_file()
    ).resolve()
    for relative, expected in PINS.items():
        path = root / relative
        require(
            path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
            "pinned source path rejected",
        )
        require(git_blob_sha1(path.read_bytes()) == expected, "pinned source mismatch")
    binding = hashlib.sha1(
        json.dumps(PINS, sort_keys=True).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()
    metrics["source_binding"] = binding
    metrics["source_files_verified"] = len(PINS)

    with tempfile.TemporaryDirectory(prefix="vincent-cpu-fold-", dir="/tmp") as temporary:
        scratch = Path(temporary)
        (scratch / "config.json").write_text(json.dumps(CONFIG, sort_keys=True))
        deadline = time.monotonic() + CONFIG["max_seconds"]
        gemm_library = scratch / "libvincent_vfold_gemm.so"
        subprocess.run(
            [
                "cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                "-fno-fast-math", "-fno-strict-aliasing", "-fPIC", "-shared",
                str(root / "experiments/v9b_r3/prototype/vfold_gemm.c"),
                "-o", str(gemm_library),
            ],
            cwd=root, check=True, timeout=30,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        os.environ["VINCENT_VFOLD_GEMM_LIBRARY"] = str(gemm_library)
        metrics["portable_gemm_compiled"] = True
        metrics["stage"] = "PRIVATE_CPU_CHILD"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.v9b_r3.actual_checkpoint_fold_child",
                str(scratch),
                binding,
                str(deadline),
            ],
            cwd=root,
            check=False,
            timeout=CONFIG["max_seconds"] + 30,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        metrics["child_returncode"] = completed.returncode
        receipt_path = scratch / "fold.json"
        require(receipt_path.is_file() and receipt_path.stat().st_size <= 4 * 1024 * 1024,
                "child receipt missing or oversized")
        child = json.loads(receipt_path.read_text())
        metrics["child_status"] = child.get("status")
        metrics["child_stage"] = child.get("stage")
        metrics["child_error_type"] = child.get("error_type")
        metrics["child_error_module"] = child.get("error_module")
        metrics["child_peak_rss_bytes"] = child.get("peak_rss_bytes")
        metrics["restore_seconds"] = child.get("restore_seconds")
        metrics["tokenizer_sha256"] = child.get("tokenizer_sha256")
        metrics["checkpoint_assets_verified"] = child.get("checkpoint_assets_verified")
        metrics["checkpoint_verified_bytes"] = child.get("checkpoint_verified_bytes")
        metrics["model_parameter_inventory"] = child.get("model_parameter_inventory")
        if child.get("status") == "COMPLETE":
            result = child.get("result", {})
            metrics["result"] = result
            metrics["actual_model"] = result.get("actual_model") is True
            metrics["model_state_unchanged"] = result.get("model_state_unchanged") is True
            metrics["checkpoint_inventory_unchanged"] = result.get("checkpoint_inventory_unchanged") is True
            metrics["parent_unchanged"] = (
                metrics["model_state_unchanged"] and metrics["checkpoint_inventory_unchanged"]
            )
            metrics["status"] = TOKEN + "_COMPLETE"
        else:
            metrics["status"] = TOKEN + "_HOLD_" + str(child.get("stage", "UNKNOWN"))
            metrics["parent_unchanged"] = False
except Exception as exc:
    metrics["status"] = TOKEN + "_HOLD_" + type(exc).__name__
    metrics["parent_error_type"] = type(exc).__name__
    metrics["parent_unchanged"] = False

metrics["elapsed_seconds"] = time.monotonic() - started
metrics["parent_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
dbutils.notebook.exit(json.dumps(metrics, sort_keys=True, allow_nan=False))

# Reviewed entrypoint: actual-checkpoint 50-prompt CPU-only comparison; immutable PINS above.

# Admission invariant: the reviewed digest binds the complete 50-prompt notebook source.

# Review contract: fixed source pins and zero-write execution remain mandatory.

# Portable GEMM is optional and remains behind full-logit audit and exact-token checks.

# Runtime integration gate: the C kernel is exercised only by the folded FP32 slice compiler.

# Review trailer is recomputed whenever the pinned runtime source set changes.
