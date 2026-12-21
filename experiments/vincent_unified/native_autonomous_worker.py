"""Private CPU worker for resumable actual-model native adapter research.

Reads the pinned Vincent parent checkpoint and writes campaign journals/snapshots
only beneath a separate owner-private research directory. Never promotes weights.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import time

GIB = 1024 ** 3
TOPOLOGY = {
    "parameters": 73586059,
    "persistent": 543840384,
    "semantic": 617426443,
    "peer_banks": 27,
    "expansion_blocks": 56,
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _atomic_json(path: Path, value):
    import tempfile
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".receipt-", dir=str(path.parent))
    tmp = Path(name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        tmp.unlink(missing_ok=True)


def _bind_worker_config(cfg, manifest):
    """Bind the externally reviewed campaign to the immutable parent and tokenizer."""
    plan, rows = cfg["plan"], cfg["rows"]
    _require(plan["parent"] == manifest, "worker_parent_manifest")
    _require(plan["tokenizer"] == cfg["tokenizer_sha256"], "worker_tokenizer_binding")
    return plan, rows


def _committed_steps(journal):
    # A partial ticket is already persisted; do not report zero until an arm ends.
    completed = journal.get("completed", [])
    current = journal.get("current")
    return sum(int(item["step"]) for item in completed) + (int(current["step"]) if current else 0)


def run_worker(root, memory_root, tickets, deadline):
    started = time.monotonic()
    root = Path(root)
    memory_root = Path(memory_root)
    result = {
        "status": "HOLD",
        "actual_model": False,
        "stage": "ADMISSION",
        "optimizer_steps": 0,
        "remote_bytes_written": 0,
        "promotion_allowed": False,
    }
    try:
        from experiments.v9b_round7_pilot.admit import private, VOLUME, require
        private()
        require(root.is_absolute() and root.is_dir() and not root.is_symlink()
                and root.resolve() == root and root.stat().st_uid == os.geteuid()
                and not root.stat().st_mode & 0o077, "campaign_root")
        require(memory_root.is_absolute() and memory_root.is_dir()
                and not memory_root.is_symlink() and memory_root.resolve() == memory_root
                and memory_root.stat().st_uid == os.geteuid()
                and not memory_root.stat().st_mode & 0o077, "memory_root")
        require(type(tickets) is int and 1 <= tickets <= 20, "ticket_budget")
        require(time.monotonic() < deadline, "deadline")
        cfg_path = root / "config.json"
        require(cfg_path.is_file() and not cfg_path.is_symlink()
                and cfg_path.stat().st_uid == os.geteuid()
                and not cfg_path.stat().st_mode & 0o077
                and cfg_path.stat().st_size <= 4 * 1024**2, "campaign_config")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        from bridge.private_v9b_bundle import MANIFEST
        plan, rows = _bind_worker_config(cfg, MANIFEST)

        from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
        threads = preflight_unified_actual()
        require(threads == 4, "cpu_preflight")
        import torch
        require(torch.version.cuda is None and not torch.cuda.is_available(), "cpu_only")
        torch.set_num_threads(threads)

        from bridge.private_v9b_bundle import PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from experiments.vincent_unified.autonomous_native import NativeResearch
        from experiments.vincent_unified.engine import Unified
        from experiments.vincent_unified.unified_native_child import semantic_inventory
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint

        result["stage"] = "PARENT_INVENTORY"
        before = inventory(VOLUME)
        require(len(before) == 16, "immutable_checkpoint_inventory")

        def guard(minimum=GIB):
            require(time.monotonic() < deadline, "deadline")
            require(available_memory() >= minimum, "memory_budget")

        scratch = root / "optimizer"
        scratch.mkdir(mode=0o700, exist_ok=True)
        os.chmod(scratch, 0o700)

        def factory(lr):
            guard(6 * GIB)
            model, tokenizer, _ = restore_expanded_checkpoint(VOLUME / PARENT)
            counts = semantic_inventory(model)
            expected = {
                "parameters": TOPOLOGY["parameters"],
                "persistent": TOPOLOGY["persistent"],
                "semantic": TOPOLOGY["semantic"],
                "peer_banks": TOPOLOGY["peer_banks"],
                "expansion_blocks": TOPOLOGY["expansion_blocks"],
            }
            require(counts == expected, "actual_parent_topology")
            require(tokenizer.sha256() == cfg["tokenizer_sha256"], "tokenizer_drift")
            engine = Unified(model, scratch, lr=lr, chunk=65536)
            require(engine.opt.lr == lr, "optimizer_rate")
            result["actual_model"] = True
            return engine

        result["stage"] = "CONTROLLER"
        controller = NativeResearch(
            root.resolve(), plan, rows, factory, guard,
            memory_root=memory_root.resolve(),
        )
        result["stage"] = "TICKET"
        outcome = controller.run(tickets)
        journal = controller._read()
        memory = controller._read_memory()
        result["stage"] = "PARENT_READBACK"
        after = inventory(VOLUME)
        require(after == before, "immutable_checkpoint_changed")
        completed = journal.get("completed", [])
        result.update(
            stage="RECEIPT",
            status=outcome.get("status", journal.get("status", "UNKNOWN")),
            controller_status=journal.get("status"),
            run_status=outcome.get("status"),
            plan_sha256=controller.pin,
            source_sha256=plan["source"],
            tokenizer_sha256=cfg["tokenizer_sha256"],
            parent_id=plan["parent"],
            parent_topology=TOPOLOGY,
            checkpoint_inventory_entries=len(before),
            checkpoint_inventory_sha256=hashlib.sha256(_canonical(before)).hexdigest(),
            parent_inventory_unchanged=True,
            arms_completed=len(completed),
            completed_arms=completed,
            optimizer_steps=_committed_steps(journal),
            growth=outcome.get("growth"),
            remembered_plans=len(memory.get("records", {})),
            tickets=journal.get("ticks", 0),
            cpu_threads=threads,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            process_cpu_seconds=time.process_time(),
            elapsed_seconds=time.monotonic() - started,
            remote_bytes_written=0,
            promotion_allowed=False,
            scientific_admission=False,
        )
        _atomic_json(root / "worker-latest.json", result)
        return result
    except BaseException as exc:
        result.update(
            status="HOLD",
            error_type=type(exc).__name__,
            optimizer_steps=None,  # unknown on failure; never represent partial progress as zero
            elapsed_seconds=time.monotonic() - started,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            process_cpu_seconds=time.process_time(),
            promotion_allowed=False,
        )
        try:
            _atomic_json(root / "worker-latest.json", result)
        except Exception:
            pass
        return result


if __name__ == "__main__":
    import sys
    doc = run_worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
