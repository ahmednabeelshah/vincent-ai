# Databricks notebook source
# Private readback and ephemeral storage semantics only. No model training.
import fcntl, hashlib, json, os, re, stat, sys, tempfile, time
from pathlib import Path

PINS={"bridge/private_v9b_bundle.py":"2a8632fdd55208c8a86c74d3fdd5b7c4f7a4c4d4","experiments/v9b_engine/__init__.py":"ed8f22ce85dc472bfda368b9174912d0a16035f7","experiments/v9b_engine/resources.py":"e7d6cb7f1cc3de06b197536e09b62715bf686f8b","experiments/v9b_r3/cpu_runtime.py":"d7a8237ebcd4a11da5a5abefc651ef1d40607d3a","experiments/v9b_round7_complete/__init__.py":"ebaec5fbb6255e1d9b929301b7fb3e199c208923","experiments/v9b_round7_complete/audit.py":"ea4b87c2b6d1cdcdddc423f3db5039a76ebdb690","experiments/v9b_round7_complete/semantics.py":"71512c4c69e41c01b24050cc1dd800c1df91f7b2","experiments/v9b_round7_learning/__init__.py":"db29f31580f44861eb4c565bef886f2c77a621cc","experiments/v9b_round7_learning/semantic.py":"9c4e4f7862b1add298299bb7d1c8ce8b75551479","experiments/v9b_round7_origin/__init__.py":"8aed73f2cc5f02b224b364244157f2f92ed65269","experiments/v9b_round7_origin/admission.py":"d0259b8f1c5a04717cd5f454cc9d315269b2f0b2","experiments/v9b_round7_origin/legacy/__init__.py":"0be7fc2a2825d0351f80e50e4b3598b09c566879","experiments/v9b_round7_origin/legacy/common.py":"e398abb25f5298448e310c1a78e4ca58057ee625","experiments/v9b_round7_origin/legacy/core.py":"b3f1828e9a8f5c2e413db5bc46eed847f193c856","experiments/v9b_round7_origin/legacy/funding.py":"5a2f7f6cdb6bde8c968af2db4ad79a370fd0a5bf","experiments/v9b_round7_origin/legacy/margin.py":"34ca4473c6ecefc9eb93c8f80236edc5d6eb7727","experiments/v9b_round7_origin/legacy/micro.py":"1c64c1a13f449e5d078fa05244cfd3eda154844d","experiments/v9b_round7_origin/legacy/pnl.py":"e23c21bc8336e423988b59e1752df4c1ecae769d","experiments/v9b_round7_origin/legacy/research.py":"04ee2a0dd62ece30b7e3d2bbd6158d8c2b033943","experiments/v9b_round7_origin/legacy/risk.py":"fed66ab8e04cb896d073889739d25b4967c6e03b","experiments/v9b_round7_origin/legacy/rupaiyya_ref.py":"3f1a25aed4242f9a401ccfa40f70923f24f5b8d2","experiments/v9b_round7_origin/legacy/scanner.py":"dceb4636042a04e84fb7fd49686e1122aecb2e03","experiments/v9b_round7_origin/legacy/sizing.py":"4575e3f9ff8609e71d9f2c100413b9db16296538","experiments/v9b_round7_origin/reconstruct.py":"e777686358f92fb4f23dbe1da52bdc06fc89f055","experiments/v9b_round7_pilot/__init__.py":"0b23ab671387711e42b166c9ea62e3dfb515507e","experiments/v9b_round7_pilot/admit.py":"e8c8e1f8a8abca6255419bb6b9ea984d69875744","experiments/v9b_round7_pilot/data.py":"a1abf9a2e495f8cbb6d6a0f81ee85cb960207127","experiments/v9b_round7_pilot/runtime.py":"375440bb848d6e9d3deec6bf2dc3e2e1fa0cb126","experiments/v9b_round7_revision/__init__.py":"a226bcbc5ccb6f394660421db3ede3e2d03dc5db","experiments/v9b_round7_revision/source_join.py":"30f7ffca454e1ec42a652f3c12c4dea5b6381825","experiments/vincent_unified/unified_native.py":"9899648ed7c1ebbdb8e12336846d0a8459e4bc5f","experiments/vincent_unified/unified_native_child.py":"5e374899a2312f8194da300bf6a44d9e5c22133d","vincent/__init__.py":"17aa62329698f635aa0975b1b969ea6e03b7a30a","vincent/learning_core/__init__.py":"354fc5fbcc6c0920aaa8631c4a273ff2d2e39ac7","vincent/learning_core/cycle.py":"1843c731a4079dcfeb9bd71448de83e16e82897a","vincent/learning_core/encoding.py":"99de3e44aaaa846d42294774d65b730bd9193250","vincent/learning_core/tasks.py":"e41349543b19e155174cb9a99f40a5780ae7c892","vincent/learning_core/train.py":"55c26d862d601a89d770e954f16d9c895fd4636b","vincent/neural_fusion/__init__.py":"3453e43f8c6a76bb31644d90b9c8f19b4a942e43","vincent/neural_fusion/arithmetic_continuation.py":"2bb080e8e08fdb8ce3f4df53749232022540b8fe","vincent/neural_fusion/build_trading_corpus.py":"798ad22ecb121ffde19835b074f30ddf0dde45b0","vincent/neural_fusion/cloud_execution.py":"72d6de9057746f560d28f1b288c9aefa77a02ad2","vincent/neural_fusion/expanded_fusion.py":"9c6968201eac03217f71cc98be235d1d0f061936","vincent/neural_fusion/frontier_datasets.py":"67c437612276f3bd12d29474520bfd7aca82a430","vincent/neural_fusion/fusion_architecture.py":"cbd1e9124cbad3ff15e7a34ff1b63f57d7e6da29","vincent/neural_fusion/fusion_optimization.py":"f65a0325616f5b13e62906aa4a5409f48594fa19","vincent/neural_fusion/paired_checkpoint_eval.py":"495cc45ef80216930edcd811817883169e6f072f","vincent/neural_fusion/source_review.py":"c05e3fdb43e96b66f3e3bebe3fab3132477d5d06","vincent/neural_fusion/structured_arithmetic.py":"a371731147b6397b98e8995eec4467fe6c615223","vincent/neural_fusion/unified_trading.py":"9be781ec36f9976785538368654a6b8e3fe491d9","vincent/neural_fusion/vincent_native/__init__.py":"058479ce881817a23957f6205532722c4ab3625a","vincent/neural_fusion/vincent_native/alignment_and_compression.py":"7478ad55010a0709c64d992b6e810fbd67ca297f","vincent/neural_fusion/vincent_native/architecture.py":"27ff7c16506f56218a2e4eeec3db3925bc2e824c","vincent/neural_fusion/vincent_native/generated_references.py":"ba4765a2f8e118646a29dfecd28d54eb5a5aeda2","vincent/neural_fusion/vincent_native/pilot_acceptance.py":"be13bb014f809e19b7207417ab9de294204292bc","vincent/neural_fusion/vincent_native/tokenizer.py":"5ec874f16d40e32a61a50b8f7fbd28362657ff77","vincent/neural_fusion/vincent_native/training_and_datasets.py":"8b0cb14f381dbc2622b0b372868e293f32e4dd8f","experiments/vincent_unified/autonomous_native.py":"7c7afd01c4a66d428a41f0b7537779deb365d55c","experiments/vincent_unified/engine.py":"6c1996522abd1bbda1dba332f2669f6a0cf05dc2","experiments/vincent_unified/growth_architecture.py":"9a7e2cb3d037ad44061413ea813945b079639166","experiments/vincent_unified/growth_controller.py":"9d095778bae39ffdaadb2a6eea15deb765e4de97","experiments/vincent_unified/native_growth_modules.py":"c6172cd52f2bc6d746bffee1585b7509767278c0","experiments/vincent_unified/scoped_snapshot.py":"85bc8a5f67fadb1571bf71e520d0190af7eac4bd","experiments/vincent_unified/snapshot.py":"03fdbd40a37d0fa15c2dc8269028b8df743f1b5f","experiments/vincent_unified/mode_contract.py":"84dffe312c1a5307c7659e846a5df4f4500be055","experiments/vincent_unified/native_autonomous_worker.py":"681f19ba01b4daae424b4b767f41b9b6e4d822c3","experiments/v9b_engine/optimizer.py":"ef3adcac0f3c616e14200828917ca9bc99cf1830","experiments/v9b_engine/workload.py":"d6045094f6151f490a06c36fee6eec6ca3073067","experiments/vincent_b/__init__.py":"e69de29bb2d1d6434b8b29ae775ad8c2e48c5391","experiments/vincent_b/block_adam.py":"8cc730eb745390ddd6d89bc3111d3e503e7b0325","experiments/vincent_b/convert.py":"35e4462abb0039e3e9ee480b8e008540f87e1497","experiments/vincent_b/stream.py":"e4df35a44c1f242b0acfd959a2942fb8994b23f4","vincent/neural_fusion/vincent_native/global_width.py":"f776624a8bfb15ee27624d681a540946f7839eaf"}

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def root_at(start):
    start = Path(start).resolve()
    for p in (start, *start.parents):
        if (p / "experiments/vincent_unified/native_autonomous_worker.py").is_file():
            return p
    raise ValueError("SOURCE_ROOT_NOT_FOUND")

def verify_snapshot(root, c):
    z = c.get("checkpoint")
    if not z:
        check(c.get("step", 0) == 0, "MISSING_COMMITTED_CHECKPOINT")
        return 0
    name = z["file"]
    check(re.fullmatch(r"[a-f0-9]{32}\.snapshot", name), "INVALID_SNAPSHOT_NAME")
    p = root / name
    with os.fdopen(os.open(p, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        st = os.fstat(f.fileno())
        check(stat.S_ISREG(st.st_mode) and 0 < st.st_size == z["bytes"] <= 1 << 30, "SNAPSHOT_LENGTH")
        check(hashlib.file_digest(f, "sha256").hexdigest() == z["sha256"], "SNAPSHOT_DIGEST")
    check(z["cursor"] == z["steps"] == c["step"], "SNAPSHOT_CURSOR")
    return st.st_size

def inspect_campaigns(base, result):
    result.update(campaign_count=0, journal_count=0, snapshot_count=0, snapshot_bytes=0,
                  committed_optimizer_steps=0, campaign_statuses={})
    if not base.exists():
        return
    check(base.is_dir() and not base.is_symlink(), "UNSAFE_BASE")
    for root in sorted(base.glob("campaign-*")):
        check(root.is_dir() and not root.is_symlink(), "UNSAFE_CAMPAIGN")
        result["campaign_count"] += 1
        check(result["campaign_count"] <= 128, "INVENTORY_BOUND")
        journal = root / "journal.json"
        if not journal.exists():
            continue
        check(journal.is_file() and not journal.is_symlink() and journal.stat().st_size <= 2 << 20, "UNSAFE_JOURNAL")
        j = json.loads(journal.read_text())
        result["journal_count"] += 1
        status = j.get("status")
        check(status in {"READY","RUNNING","COMPLETE","INTEGRITY_STOP","BUDGET_STOP"}, "UNKNOWN_STATUS")
        result["campaign_statuses"][status] = result["campaign_statuses"].get(status, 0) + 1
        for c in j["completed"] + ([j["current"]] if j.get("current") is not None else []):
            size = verify_snapshot(root, c)
            result["committed_optimizer_steps"] += c.get("step", 0)
            if size:
                result["snapshot_count"] += 1
                result["snapshot_bytes"] += size

def probe_storage(volume, result):
    # Do not touch an existing campaign, lock, parent, or snapshot. Use a unique
    # private ephemeral directory; test exactly the operations the writer needs.
    result["stage"] = "STORAGE_MKDIR"
    with tempfile.TemporaryDirectory(prefix=".native-custody-check-", dir=volume) as temp:
        p = Path(temp)
        result["stage"] = "STORAGE_MODE"
        os.chmod(p, 0o700)
        st = p.stat()
        check(st.st_uid == os.geteuid() and not st.st_mode & 0o077, "PRIVATE_MODE")
        result["private_mode"] = True
        result["stage"] = "STORAGE_LOCK"
        fd = os.open(p / "lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        result["flock"] = True
        result["stage"] = "STORAGE_FILE_SYNC"
        src = p / "src"
        with open(src, "xb") as f:
            f.write(b"vincent-custody-contract-v1")
            f.flush()
            os.fsync(f.fileno())
        result["file_fsync"] = True
        result["stage"] = "STORAGE_LINK"
        link = p / "link"
        os.link(src, link)
        check(link.read_bytes() == src.read_bytes(), "LINK_READBACK")
        result["hardlink"] = True
        result["stage"] = "STORAGE_REPLACE"
        dst = p / "dst"
        os.replace(src, dst)
        check(dst.read_bytes() == b"vincent-custody-contract-v1", "REPLACE_READBACK")
        result["atomic_replace"] = True
        result["stage"] = "STORAGE_DIR_SYNC"
        fd = os.open(p, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        result["directory_fsync"] = True

result = {"stage":"SOURCE", "actual_model":False, "optimizer_steps":0,
          "training_started":False, "parent_unchanged":None, "promotion_allowed":False,
          "quality_claim_allowed":False, "private_mode":False, "flock":False,
          "file_fsync":False, "hardlink":False, "atomic_replace":False, "directory_fsync":False}
started = time.monotonic()
try:
    check(os.getenv("GITHUB_ACTIONS") != "true" and os.getenv("VINCENT_CPU_PROFILE") != "github-public", "PRIVATE_ONLY")
    root = root_at(Path.cwd())
    for name, expected in PINS.items():
        p = root / name
        check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root), "SOURCE_PATH")
        b = p.read_bytes()
        check(hashlib.sha1(b"blob " + str(len(b)).encode() + bytes([0]) + b).hexdigest() == expected, "PIN_MISMATCH")
    result["source_pins_verified"] = len(PINS)
    sys.path.insert(0, str(root))
    result["stage"] = "PRIVATE_ADMISSION"
    from experiments.v9b_round7_pilot.admit import private, VOLUME
    private()
    from bridge.private_v9b_bundle import inventory
    result["stage"] = "PARENT_INVENTORY"
    before = inventory(VOLUME)
    check(len(before) == 16, "PARENT_INVENTORY")
    result["parent_inventory_entries"] = len(before)
    try:
        result["stage"] = "CAMPAIGN_READBACK"
        inspect_campaigns(VOLUME / "research" / "native-adapter", result)
        probe_storage(VOLUME, result)
        status = "NATIVE_CUSTODY_DIAGNOSTIC_PASS"
    finally:
        result["parent_unchanged"] = inventory(VOLUME) == before
        check(result["parent_unchanged"], "PARENT_CHANGED")
except Exception as exc:
    result["child_error_type"] = type(exc).__name__
    result["errno"] = getattr(exc, "errno", None)
    status = "NATIVE_CUSTODY_DIAGNOSTIC_HOLD_" + result["stage"]
result["elapsed_s"] = time.monotonic() - started
dbutils.notebook.exit(json.dumps({"status":status, "execution_device":"cpu",
    "promotion_allowed":False, "quality_claim_allowed":False,
    "quality_gate":{"status":status,"result":result}}, sort_keys=True, allow_nan=False))
