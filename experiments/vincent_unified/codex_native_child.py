"""Private child for the Codex native bank dispatch diagnostic. Reads the parent volume, writes only a small JSON receipt.

    python -m experiments.vincent_unified.codex_native_child <scratch_dir> <dispatch> <source_binding> <deadline_monotonic>

Zero optimizer steps. The parent checkpoint is opened read only and the immutable inventory is compared before and after. The
restored graph is promoted in memory to the disposable full FP32 form that Codex's diagnostic demands, the promoted counts are
checked against the counts measured on the real parent by an earlier actual run, and the receipt carries counts and rates only.
"""
import json
import os
import sys
import time
from pathlib import Path

GIB = 1024 ** 3
PROMOTE_HEADROOM = 2469705772 + GIB
MODE = "dispatch"


def write(root: Path, doc: dict) -> None:
    (root / (MODE + ".json")).write_text(json.dumps(doc, sort_keys=True, allow_nan=False))


def child(root: Path, mode: str, binding: str, deadline: float) -> None:
    receipt = dict(mode=mode, status="HOLD", stage="ADMISSION", source_binding=binding, actual_model=False,
                   optimizer_steps=0, remote_bytes_written=0, promotion_allowed=False)
    try:
        from experiments.v9b_round7_pilot.admit import private, VOLUME, require
        private()
        require(root.is_absolute() and root.is_dir() and not root.is_symlink() and root.stat().st_uid == os.geteuid(), "scratch")
        require(mode == MODE and len(binding) == 40, "arguments")
        cfg = json.loads((root / "config.json").read_text())
        receipt["stage"] = "PREFLIGHT"
        from experiments.v9b_round7_pilot.runtime import preflight
        threads = preflight()
        require(threads == 4, "locked CPU thread count")
        import torch
        torch.set_num_threads(threads)
        from bridge.private_v9b_bundle import MANIFEST, PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from experiments.vincent_b.convert import promote_disposable
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
        from experiments.vincent_unified import codex_native_logic as L

        def guard(ram=GIB):
            require(time.monotonic() < deadline and available_memory() >= ram, "resource envelope")

        def blocks_of(m):
            return sum(len(p.blocks) for _, p in m.iter_peers() if isinstance(p, PeerBlockBank))

        receipt["stage"] = "INVENTORY"
        before = inventory(VOLUME)
        require(len(before) == 16, "immutable inventory")
        receipt["stage"] = "SOURCE"
        diag = L.load_diagnostic()
        receipt["stage"] = "LOAD"
        guard(6 * GIB)
        model, tok, _ = restore_expanded_checkpoint(VOLUME / PARENT)
        receipt["restored"] = L.check_restored(model, blocks_of)
        require(cfg["max_len"] <= model.max_seq_len, "context bound")
        receipt["stage"] = "PROMOTE"
        guard(PROMOTE_HEADROOM)
        receipt["promoted"] = L.promote_checked(model, promote_disposable)
        receipt["stage"] = "ROWS"
        rows, summary = L.build_rows(tok, diag, model.vocab_size, cfg["per_family"], cfg["max_len"], cfg["positions"])
        receipt["rows"] = summary
        with open(root / (MODE + ".partial.jsonl"), "a") as f:
            f.write(json.dumps(dict(restored=receipt["restored"], promoted=receipt["promoted"], rows=summary),
                               sort_keys=True, allow_nan=False) + "\n")
        receipt["stage"] = "RUN"
        custody = L.custody_identity(inventory, VOLUME, MANIFEST, before)
        result = diag.run_private_diagnostic(lambda: model, rows, verify_parent_custody=custody,
                                             expected_parent_identity=MANIFEST,
                                             **L.diagnostic_kwargs(model, cfg, guard))
        receipt["stage"] = "VERIFY"
        require(inventory(VOLUME) == before, "parent or input changed")
        receipt.update(status="COMPLETE", stage="COMPLETE", actual_model=True, parent_unchanged=True, threads=threads,
                       tokenizer_sha256=tok.sha256(), full_parameters=sum(p.numel() for p in model.parameters()),
                       optimizer_steps=0, result=L.sanitize(result))
    except BaseException as exc:  # noqa: BLE001 - receipt must always be written; no raw message is recorded
        receipt["error_type"] = type(exc).__name__
        raise
    finally:
        write(root, receipt)


if __name__ == "__main__":
    child(Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]))
