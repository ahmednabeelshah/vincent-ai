"""Private child for the actual-model learning-core experiment. Reads the parent volume, writes only a small JSON receipt.

    python -m experiments.vincent_unified.unified_native_child <scratch_dir> <baseline|scoped> <source_binding> <deadline_monotonic>

The parent checkpoint is opened read-only, the immutable inventory is compared before and after, the output projection is
only ever swapped in memory and restored byte for byte, and the receipt carries no private text, only counts and rates.
"""
import json
import os
import sys
import time
from pathlib import Path

GIB = 1024 ** 3
TOPOLOGY = dict(peers=27, blocks=56, parameters=73586059)


def write(root: Path, mode: str, doc: dict) -> None:
    (root / (mode + ".json")).write_text(json.dumps(doc, sort_keys=True, allow_nan=False))


def child(root: Path, mode: str, binding: str, deadline: float) -> None:
    receipt = dict(mode=mode, status="HOLD", stage="ADMISSION", source_binding=binding, actual_model=False,
                   optimizer_steps=0, remote_bytes_written=0, promotion_allowed=False)
    try:
        from experiments.v9b_round7_pilot.admit import private, VOLUME, require
        private()
        require(root.is_absolute() and root.is_dir() and not root.is_symlink() and root.stat().st_uid == os.geteuid(), "scratch")
        require(mode in ("baseline", "scoped") and len(binding) == 40, "arguments")
        cfg = json.loads((root / "config.json").read_text())
        receipt["stage"] = "PREFLIGHT"
        from experiments.v9b_round7_pilot.runtime import preflight
        threads = preflight()
        require(threads == 4, "locked CPU thread count")
        import torch
        torch.set_num_threads(threads)
        from bridge.private_v9b_bundle import PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank

        def guard(ram=GIB):
            require(time.monotonic() < deadline and available_memory() >= ram, "resource envelope")

        receipt["stage"] = "INVENTORY"
        before = inventory(VOLUME)
        require(len(before) == 16, "immutable inventory")
        receipt["stage"] = "LOAD"
        guard(6 * GIB)
        model, tok, _ = restore_expanded_checkpoint(VOLUME / PARENT)
        require(len(model.peer_ids) == TOPOLOGY["peers"] and sum(len(p.blocks) for _, p in model.iter_peers()
                if isinstance(p, PeerBlockBank)) == TOPOLOGY["blocks"] and
                sum(p.numel() for p in model.parameters()) == TOPOLOGY["parameters"], "parent topology")
        require(cfg["max_len"] <= model.max_seq_len, "context bound")
        for p in model.parameters():
            p.requires_grad_(False)
        from experiments.vincent_unified.unified_native import run_baseline, run_scoped
        receipt["stage"] = "RUN"
        partial = root / (mode + ".partial.jsonl")

        def emit(doc):
            with open(partial, "a") as f:
                f.write(json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
        result = run_baseline(model, tok, cfg, guard) if mode == "baseline" else run_scoped(model, tok, cfg, guard, emit)
        receipt["stage"] = "VERIFY"
        require(inventory(VOLUME) == before, "parent or input changed")
        receipt.update(status="COMPLETE", stage="COMPLETE", actual_model=True, parent_unchanged=True, threads=threads,
                       tokenizer_sha256=tok.sha256(), full_parameters=sum(p.numel() for p in model.parameters()),
                       optimizer_steps=result["optimizer_steps"], result=result)
    except BaseException as exc:  # noqa: BLE001 - receipt must always be written; no raw message is recorded
        receipt["error_type"] = type(exc).__name__
        raise
    finally:
        write(root, mode, receipt)


if __name__ == "__main__":
    child(Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]))
