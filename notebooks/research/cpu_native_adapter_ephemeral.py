# Databricks notebook source
# Actual native adapter exploratory cycle on Databricks-private ephemeral POSIX scratch.
# Candidate snapshots are NOT externally persistent; no promotion or volume writes.
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace

PINS={"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_round7_complete/__init__.py":"ebaec5fbb6255e1d9b929301b7fb3e199c208923","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_learning/__init__.py":"db29f31580f44861eb4c565bef886f2c77a621cc","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/__init__.py":"8aed73f2cc5f02b224b364244157f2f92ed65269","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","experiments/v9b_round7_pilot/runtime.py":"375440bb848d6e9d3deec6bf2dc3e2e1fa0cb126","experiments/v9b_round7_revision/__init__.py":"a226bcbc5ccb6f394660421db3ede3e2d03dc5db","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/vincent_unified/unified_native.py":"9899648ed7c1ebbdb8e12336846d0a8459e4bc5f","experiments/vincent_unified/unified_native_child.py":"5e374899a2312f8194da300bf6a44d9e5c22133d","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/learning_core/__init__.py":"354fc5fbcc6c0920aaa8631c4a273ff2d2e39ac7","vincent/learning_core/cycle.py":"1843c731a4079dcfeb9bd71448de83e16e82897a","vincent/learning_core/encoding.py":"99de3e44aaaa846d42294774d65b730bd9193250","vincent/learning_core/tasks.py":"e41349543b19e155174cb9a99f40a5780ae7c892","vincent/learning_core/train.py":"55c26d862d601a89d770e954f16d9c895fd4636b","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/build_trading_corpus.py":"798ad22ecb121ffde19835b074f30ddf0dde45b0","vincent/neural_fusion/cloud_execution.py":"72d6de9057746f560d28f1b288c9aefa77a02ad2","vincent/neural_fusion/expanded_fusion.py":"9c6968201eac03217f71cc98be235d1d0f061936","vincent/neural_fusion/frontier_datasets.py":"67c437612276f3bd12d29474520bfd7aca82a430","vincent/neural_fusion/fusion_architecture.py":"cbd1e9124cbad3ff15e7a34ff1b63f57d7e6da29","vincent/neural_fusion/fusion_optimization.py":"f65a0325616f5b13e62906aa4a5409f48594fa19","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/source_review.py":"c05e3fdb43e96b66f3e3bebe3fab3132477d5d06","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/unified_trading.py":"9be781ec36f9976785538368654a6b8e3fe491d9","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"27ff7c16506f56218a2e4eeec3db3925bc2e824c","vincent/neural_fusion/vincent_native/generated_references.py":"ba4765a2f8e118646a29dfecd28d54eb5a5aeda2","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f","experiments/vincent_unified/autonomous_native.py":"7c7afd01c4a66d428a41f0b7537779deb365d55c","experiments/vincent_unified/engine.py":"6c1996522abd1bbda1dba332f2669f6a0cf05dc2","experiments/vincent_unified/growth_architecture.py":"9a7e2cb3d037ad44061413ea813945b079639166","experiments/vincent_unified/growth_controller.py":"9d095778bae39ffdaadb2a6eea15deb765e4de97","experiments/vincent_unified/native_growth_modules.py":"c6172cd52f2bc6d746bffee1585b7509767278c0","experiments/vincent_unified/scoped_snapshot.py":"85bc8a5f67fadb1571bf71e520d0190af7eac4bd","experiments/vincent_unified/snapshot.py":"03fdbd40a37d0fa15c2dc8269028b8df743f1b5f","experiments/vincent_unified/mode_contract.py":"84dffe312c1a5307c7659e846a5df4f4500be055","experiments/vincent_unified/native_autonomous_worker.py":"681f19ba01b4daae424b4b767f41b9b6e4d822c3","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","experiments/vincent_b/__init__.py":"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391","experiments/vincent_b/block_adam.py":"8cc730eb745390ddd6d89bc3111d3e503e7b0325","experiments/vincent_b/convert.py":"35e4462abb0039e3e9ee480b8e008540f87e1497","experiments/vincent_b/stream.py":"e4df35a44c1f242b0acfd959a2942fb8994b23f4","vincent/neural_fusion/vincent_native/global_width.py":"f776624a8bfb15ee27624d681a540946f7839eaf"}

def find_root(start):
    start = Path(start).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "experiments/vincent_unified/native_autonomous_worker.py").is_file():
            return candidate
    raise ValueError("SOURCE_ROOT_NOT_FOUND")

def resume_campaign(worker, campaign, plan, read_journal):
    """Resume the exact journal, not a fresh duplicate or an oversized ticket request."""
    first = worker(campaign, 1)
    if first.get("status") == "COMPLETE":
        return first, first
    if first.get("status") != "RUNNING":
        raise ValueError("FIRST_WORKER_HOLD")
    limit = plan["max_ticks"]
    prior = -1
    second = first
    while second.get("status") == "RUNNING":
        journal = read_journal()
        ticks = journal.get("ticks")
        if type(ticks) is not int or not 0 <= ticks < limit or ticks <= prior:
            raise ValueError("NO_REMAINING_CAMPAIGN_TICKETS")
        prior = ticks
        second = worker(campaign, min(20, limit - ticks))
    if second.get("status") != "COMPLETE":
        raise ValueError("RESUMED_CAMPAIGN_NOT_COMPLETE")
    return first, second

stage = "SOURCE"
summary = None
scratch_context = None
worker_observation = {}
before_inventory = None
try:
    ROOT = find_root(Path.cwd())
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    def git_blob_sha1(path):
        entry = ROOT / path
        require(entry.is_file() and not entry.is_symlink() and entry.resolve().is_relative_to(ROOT), "SOURCE_PATH")
        raw = entry.read_bytes()
        return hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()

    for path, expected in PINS.items():
        actual = git_blob_sha1(path)
        require(actual == expected, "PIN_MISMATCH:" + path)

    sys.path.insert(0, str(ROOT))
    stage = "PRIVATE_CPU_ADMISSION"
    from experiments.v9b_round7_pilot.admit import private, VOLUME, PARENT_ID
    private()
    from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
    threads = preflight_unified_actual()
    require(threads == 4, "CPU_THREAD_ADMISSION")

    import torch
    require(torch.version.cuda is None and not torch.cuda.is_available(), "CPU_ONLY_REQUIRED")
    from bridge.private_v9b_bundle import PARENT, inventory
    from experiments.v9b_engine.resources import available_memory
    from experiments.vincent_unified.unified_native_child import semantic_inventory, TOPOLOGY
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    from vincent.neural_fusion.vincent_native.global_width import architecture_descriptor
    from experiments.vincent_unified.growth_architecture import spec, parameter_count, estimate
    from experiments.vincent_unified.autonomous_native import bind_plan, sha
    from vincent.learning_core.encoding import Encoder

    stage = "PARENT_INVENTORY"
    before_inventory = inventory(VOLUME)
    require(len(before_inventory) == 16, "CHECKPOINT_INVENTORY_COUNT")
    require(available_memory() >= 6 * 1024**3, "INSUFFICIENT_FREE_CPU_MEMORY")

    stage = "MODEL_RESTORE"
    model, tok, _ = restore_expanded_checkpoint(VOLUME / PARENT)
    topology = semantic_inventory(model)
    expected_topology = {
        "parameters": TOPOLOGY["parameters"],
        "persistent": TOPOLOGY["persistent"],
        "semantic": TOPOLOGY["semantic"],
        "peer_banks": TOPOLOGY["peers"],
        "expansion_blocks": TOPOLOGY["blocks"],
    }
    require(topology == expected_topology, "ACTUAL_PARENT_TOPOLOGY_MISMATCH")

    stage = "PLAN_BIND"
    context = min(512, int(model.max_seq_len))
    generation_limit = 32
    require(context >= 96, "CONTEXT_TOO_SMALL")
    encoder = Encoder(tok, "bpe", "direct", max_len=context)

    def encoded_rows(rows, part):
        out = []
        for i, (family, prompt, response) in enumerate(rows):
            encoded = encoder.example(SimpleNamespace(prompt=prompt), response=response)
            require(encoded is not None, "GENERATED_EXAMPLE_TOO_LONG")
            ids = list(encoded["input_ids"])
            labels = list(encoded["labels"])
            prompt_tokens = int(encoded["prompt_tokens"])
            require(len(ids) - prompt_tokens <= generation_limit, "GENERATION_BOUND")
            require(prompt_tokens + generation_limit <= context, "CONTEXT_BOUND")
            out.append({
                "id": f"{part}-{i:02d}",
                "semantic": f"{family}:{part}:{i:02d}",
                "ids": ids,
                "labels": labels,
            })
        return out

    train_tasks = [
        ("coding", "Write a Python expression that adds variables a and b. Return only the expression.", "a + b"),
        ("reasoning", "Compute 17 plus 26. Reply exactly as ANSWER: integer.", "ANSWER: 43"),
        ("coding", "Write a Python expression that squares x. Return only the expression.", "x * x"),
        ("reasoning", "Compute 9 times 7. Reply exactly as ANSWER: integer.", "ANSWER: 63"),
        ("coding", "Write a Python expression for the first item in list items. Return only the expression.", "items[0]"),
        ("reasoning", "Compute 81 divided by 9. Reply exactly as ANSWER: integer.", "ANSWER: 9"),
        ("coding", "Write a Python expression that checks whether n is even. Return only the expression.", "n % 2 == 0"),
        ("reasoning", "Compute 58 minus 19. Reply exactly as ANSWER: integer.", "ANSWER: 39"),
        ("coding", "Write a Python expression that returns the larger of a and b. Return only the expression.", "max(a, b)"),
        ("reasoning", "Compute 13 times 8. Reply exactly as ANSWER: integer.", "ANSWER: 104"),
        ("coding", "Write a Python expression that returns the final item in list values. Return only the expression.", "values[-1]"),
        ("reasoning", "Compute 144 divided by 12. Reply exactly as ANSWER: integer.", "ANSWER: 12"),
        ("coding", "Write a Python expression that filters positive values from xs. Return only the expression.", "[x for x in xs if x > 0]"),
        ("reasoning", "Compute 37 plus 48. Reply exactly as ANSWER: integer.", "ANSWER: 85"),
        ("coding", "Write a Python expression that doubles each value in xs. Return only the expression.", "[2 * x for x in xs]"),
        ("reasoning", "Compute 96 minus 27. Reply exactly as ANSWER: integer.", "ANSWER: 69"),
    ]
    dev_tasks = [
        ("coding", "Write a Python expression that returns the absolute value of x. Return only the expression.", "abs(x)"),
        ("reasoning", "Compute 19 plus 34. Reply exactly as ANSWER: integer.", "ANSWER: 53"),
        ("coding", "Write a Python expression that sorts values in ascending order. Return only the expression.", "sorted(values)"),
        ("reasoning", "Compute 14 times 6. Reply exactly as ANSWER: integer.", "ANSWER: 84"),
    ]
    retention_tasks = [
        ("retention", "Compute 22 plus 19. Reply exactly as ANSWER: integer.", "ANSWER: 41"),
        ("retention", "Compute 8 times 12. Reply exactly as ANSWER: integer.", "ANSWER: 96"),
        ("retention", "Compute 100 minus 37. Reply exactly as ANSWER: integer.", "ANSWER: 63"),
        ("retention", "Compute 132 divided by 11. Reply exactly as ANSWER: integer.", "ANSWER: 12"),
    ]
    rows = {
        "train": encoded_rows(train_tasks, "train"),
        "dev": encoded_rows(dev_tasks, "development"),
        "retention": encoded_rows(retention_tasks, "retention"),
    }

    MAX_ADDED = 20_000_000
    arch = architecture_descriptor(
        model,
        max_added_parameters=MAX_ADDED,
        parent_parameter_coefficients=TOPOLOGY["parameters"],
        parent_persistent_coefficients=TOPOLOGY["persistent"],
    )
    validated = [spec({"kind": "width", "layer": 0, "size": 2}, arch)]
    try:
        expert_growth = spec({"kind": "experts", "layer": 0, "size": 1}, arch)
        if parameter_count(expert_growth, arch) <= MAX_ADDED:
            validated.append(expert_growth)
    except ValueError:
        pass
    if len(validated) == 1:
        validated.append(spec({"kind": "width", "layer": 0, "size": 4}, arch))
    arms = [{"growth": g, "lr": 0.0003} for g in validated]
    steps = len(train_tasks)  # one matched complete pass through the original curriculum
    MAX_BYTES = 1 << 30
    minimum_snapshot = steps * sum(estimate(a["growth"], arch)["snapshot_tensor_bytes"] for a in arms)
    require(minimum_snapshot <= MAX_BYTES, "SNAPSHOT_BUDGET")
    source_sha = hashlib.sha256(json.dumps(PINS, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    tokenizer_sha = tok.sha256()
    plan, rows = bind_plan(
        rows,
        parent=PARENT_ID,
        source=source_sha,
        tokenizer=tokenizer_sha,
        seed=20261220,
        arms=arms,
        steps=steps,
        max_ticks=len(arms) * (steps + 1),
        max_bytes=MAX_BYTES,
        context=context,
        vocab=tok.vocab_size,
        eos=tok.eos_token_id,
        generation_limit=generation_limit,
        architecture=arch,
    )
    del model, tok
    import gc
    gc.collect()

    stage = "PREVIOUS_CAMPAIGN_READ_ONLY"
    previous_base = Path(VOLUME) / "research" / "native-adapter"
    if previous_base.exists():
        require(previous_base.is_dir() and not previous_base.is_symlink(), "OLD_CAMPAIGN_ROOT")
        for old in previous_base.glob("campaign-*"):
            require(old.is_dir() and not old.is_symlink(), "OLD_CAMPAIGN_ROOT")
            require(not (old / "journal.json").exists()
                    and not list(old.glob("*.snapshot"))
                    and not (old / "worker-latest.json").exists(), "PRIOR_WORK_REQUIRES_RECONCILIATION")
    stage = "PRIVATE_DATABRICKS_SCRATCH"
    scratch_context = tempfile.TemporaryDirectory(prefix="vincent-native-ephemeral-", dir="/tmp")
    BASE = Path(scratch_context.name) / "native-adapter"
    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(BASE, 0o700)
    MEMORY_ROOT = BASE / "memory"
    MEMORY_ROOT.mkdir(exist_ok=True, mode=0o700)
    os.chmod(MEMORY_ROOT, 0o700)
    CAMPAIGN_SHA = sha(plan)
    CAMPAIGN_ROOT = BASE / ("campaign-" + CAMPAIGN_SHA[:20])
    CAMPAIGN_ROOT.mkdir(exist_ok=True, mode=0o700)
    os.chmod(CAMPAIGN_ROOT, 0o700)
    require(CAMPAIGN_ROOT.stat().st_uid == os.geteuid() and not CAMPAIGN_ROOT.stat().st_mode & 0o077,
            "CAMPAIGN_DIRECTORY_PERMISSIONS")

    config = {"plan": plan, "rows": rows, "tokenizer_sha256": tokenizer_sha}
    config_path = CAMPAIGN_ROOT / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        require(existing == config, "EXISTING_CAMPAIGN_CONFIG_MISMATCH")
    else:
        raw = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        fd = os.open(config_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())

    # Verify the shared checkpoint volume supports the controller's durability contract.
    probe_tmp = MEMORY_ROOT / ".storage-probe.tmp"
    probe = MEMORY_ROOT / ".storage-probe"
    fd = os.open(probe_tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(b"vincent-posix-recovery-probe")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(probe_tmp, probe)
    fd = os.open(MEMORY_ROOT / "lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    require(probe.read_bytes() == b"vincent-posix-recovery-probe", "POSIX_DURABILITY_PROBE")
    probe.unlink()

    stage = "CAMPAIGN_SETUP"
    deadline = time.monotonic() + 2400
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(ROOT),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "4",
    })
    def worker_process(root, tickets):
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.vincent_unified.native_autonomous_worker",
             str(root), str(MEMORY_ROOT), str(tickets), str(deadline)],
            cwd=str(ROOT), env=env, text=True, capture_output=True, timeout=2400,
        )
        require(proc.returncode == 0, "NATIVE_WORKER_PROCESS_FAILED")
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        require(bool(lines), "NATIVE_WORKER_NO_RECEIPT")
        result = json.loads(lines[-1])
        worker_observation.update(status=result.get("status"), child_error_type=result.get("error_type"),
                                  actual_model=result.get("actual_model"), optimizer_steps=result.get("optimizer_steps"))
        return result

    stage = "CAMPAIGN_WORKER"
    first_process, second_process = resume_campaign(
        worker_process, CAMPAIGN_ROOT, plan,
        lambda: json.loads((CAMPAIGN_ROOT / "journal.json").read_text(encoding="utf-8")),
    )

    stage = "REPLAY_GUARD"
    # A fresh campaign directory with the same exact plan must be stopped by persistent memory.
    replay_root = BASE / ("replay-" + CAMPAIGN_SHA[:20])
    replay_root.mkdir(exist_ok=True, mode=0o700)
    os.chmod(replay_root, 0o700)
    shutil.copyfile(config_path, replay_root / "config.json")
    os.chmod(replay_root / "config.json", 0o600)
    replay_process = worker_process(replay_root, 1)
    require(replay_process.get("status") == "RESEARCH_MEMORY_HIT", "PERSISTENT_MEMORY_DID_NOT_BLOCK_REPEAT")

    stage = "FINAL_READBACK"
    after_inventory = inventory(VOLUME)
    require(after_inventory == before_inventory, "PARENT_CHECKPOINT_OR_INPUTS_CHANGED")
    journal = json.loads((CAMPAIGN_ROOT / "journal.json").read_text(encoding="utf-8"))
    completed = journal["completed"]
    require(journal["status"] == "COMPLETE" and len(completed) == len(arms), "INCOMPLETE_RESEARCH_JOURNAL")
    optimizer_steps = sum(int(item.get("step", 0)) for item in completed)
    require(optimizer_steps == len(arms) * steps, "OPTIMIZER_STEP_COUNT_MISMATCH")

    summary = {
        "status": "ACTUAL_NATIVE_EPHEMERAL_CYCLE_COMPLETE",
        "actual_model": True,
        "parent_topology": topology,
        "parent_checkpoint_inventory_entries": len(before_inventory),
        "parent_checkpoint_inventory_unchanged": True,
        "candidate_arms": [
            {
                "growth": item["growth"],
                "trainable_parameter_count": parameter_count(item["growth"], arch),
                "optimizer_steps": item["step"],
                "last_train_loss": item.get("last_train_loss"),
                "last_gradient_global_norm": item.get("gradient_global_norm"),
                "last_gradient_clip_coefficient": item.get("gradient_clip_coefficient"),
                "nonzero_gradient_tensors": item.get("nonzero_gradient_tensors"),
                "active_parameter_tensors": item.get("active_parameter_tensors"),
                "changed_parameter_tensors": item.get("changed_parameter_tensors"),
                "development_before": item.get("dev_before"),
                "development_after": item.get("dev_after"),
                "retention_before": item.get("retention_before"),
                "retention_after": item.get("retention_after"),
                "development_loss_delta": item.get("dev_delta"),
                "retention_loss_delta": item.get("retention_delta"),
            }
            for item in completed
        ],
        "optimizer_steps": optimizer_steps,
        "checkpoint_recovery": {
            "first_process": first_process.get("status"),
            "first_process_loaded_actual_model": first_process.get("actual_model"),
            "second_process": second_process.get("status"),
            "second_process_loaded_actual_model": second_process.get("actual_model"),
            "fresh_campaign_repeat": replay_process.get("status"),
            "optimizer_moments_and_clocks_restored": (
                True if first_process.get("status") == "RUNNING"
                and second_process.get("actual_model") else None
            ),
        },
        "persistent_research_memory": False,
        "within_job_research_memory": True,
        "persistent_candidate_checkpoint": False,
        "remote_bytes_written": 0,
        "quality_claim_allowed": False,
        "growth_proposal": second_process.get("growth"),
        "ephemeral_snapshot_bytes": sum(p.stat().st_size for p in CAMPAIGN_ROOT.glob("*.snapshot") if p.is_file()),
        "external_checkpoint_publication": False,
        "paid_compute": False,
        "promotion_allowed": False,
        "scientific_admission": False,
    }
    receipt = CAMPAIGN_ROOT / "final-receipt.json"
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    os.chmod(tmp, 0o600)
    with tmp.open("rb+") as stream:
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, receipt)


except Exception as exc:
    # No exception text, private paths, raw training rows or credential values.
    summary = {"status": "ACTUAL_NATIVE_EPHEMERAL_HOLD_" + stage, "stage": stage,
               "child_error_type": worker_observation.get("child_error_type") or type(exc).__name__,
               "worker_status": worker_observation.get("status"), "actual_model": None,
               "optimizer_steps": None, "promotion_allowed": False,
               "scientific_admission": False, "quality_claim_allowed": False,
               "persistent_candidate_checkpoint": False, "remote_bytes_written": 0}
    if "CAMPAIGN_ROOT" in globals():
        try:
            j = json.loads((CAMPAIGN_ROOT / "journal.json").read_text())
            summary["controller_status"] = j.get("status")
            summary["committed_optimizer_steps"] = sum(c.get("step", 0) for c in j.get("completed", [])) + (j.get("current") or {}).get("step", 0)
            summary["snapshot_count"] = len(list(CAMPAIGN_ROOT.glob("*.snapshot")))
        except Exception:
            pass
finally:
    if before_inventory is not None:
        try:
            summary["parent_unchanged"] = inventory(VOLUME) == before_inventory
        except Exception:
            summary["parent_unchanged"] = None
        if summary["parent_unchanged"] is not True:
            summary["status"] = "ACTUAL_NATIVE_EPHEMERAL_HOLD_PARENT_READBACK"
    if scratch_context is not None:
        scratch_context.cleanup()
status = summary["status"]
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "promotion_allowed":False,"quality_claim_allowed":False,
    "quality_gate":{"status":status,"result":summary}}, sort_keys=True, allow_nan=False))
