"""V7 data repair and checkpoint-destination probe, carried over from the owner's working V6 stress run.

Dataset repair. In the owner-run V6 stress job 71 of the 1,200-row training subset and 5 of the 96 validation rows
encoded to more than 1,024 tokens (almost all verbose 24-bar `scanner.decision` Markdown tables repeating 13-digit
timestamps on every row). V7 makes the repair lossless and safe for full training:

* lossless scanner compaction (`scanner_repair.repair_scanner_row`, enabled by default) converts 24-bar
  `scanner.decision` Markdown tables into a reversible, dual-solver-verified compact CSV representation (zero
  truncation, zero precision loss) before length checking;
* any remaining over-length rows are only ever dropped WHOLE - labelled data is never truncated
  (`data.encode_chat` raises `SequenceTooLong`);
* the filter runs on the FULL train / validation splits BEFORE the family-balanced subset is drawn, so the subset
  still has TRAIN_ROWS / VAL_ROWS rows that all fit, and the over-length population is measured on the whole split;
* for full training (STAGES=all) the repair is refused, not adjusted, when the over-length fraction of a split exceeds
  `max_fraction` (default 10 %) or any family loses more than `max_family_fraction` (default 25 %) of its rows or is
  emptied: a filter that large would change what the model is trained and selected on. STAGES=stress records the same
  figures and never refuses (no training, no claim follows from a stress run);
* the frozen test set is NOT filtered (generation and reference-loss evaluation are not bound to 1,024 tokens), and
  disjointness is still checked on the unfiltered full splits.

Checkpoint permissions. `write_probe` proves, before the model loads, that the checkpoint destination accepts exactly
the operations the adapter store performs: create directories, write + fsync + read back a file, rename a file and a
directory (the store renames its .tmp-<id> directory into place), list, delete. On a Unity Catalog Volume a missing
WRITE VOLUME grant fails here in seconds instead of after a 20-minute model load.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

from vincent.quant.training import data as D
from vincent.quant.training import scanner_repair as SR

DEFAULT_MAX_FRACTION = 0.10
DEFAULT_MAX_FAMILY_FRACTION = 0.25


class LengthRepairRefused(RuntimeError):
    pass


def length_repair(rows: Sequence[Dict[str, Any]], encode: Callable[[Dict[str, Any]], Any], *, split: str,
                  family_key: str = "family", repair_scanner: bool = True) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Optionally apply lossless dual-solver-verified scanner table compaction, then keep rows `encode` accepts and
    drop (whole) the ones it rejects with `data.SequenceTooLong`. Any other encoding/verification error propagates.
    Returns (kept rows in input order, report with per-family counts)."""
    kept: List[Dict[str, Any]] = []
    fam_total: Dict[str, int] = {}
    fam_drop: Dict[str, int] = {}
    dropped_ids: List[str] = []
    scanner_repaired = 0
    for r in rows:
        fam = str(r.get(family_key, "_"))
        fam_total[fam] = fam_total.get(fam, 0) + 1
        cand = r
        if repair_scanner:
            cand, changed = SR.repair_scanner_row(r, verify=True)
            if changed:
                scanner_repaired += 1
        try:
            encode(cand)
        except D.SequenceTooLong:
            fam_drop[fam] = fam_drop.get(fam, 0) + 1
            dropped_ids.append(D.row_id(r))
            continue
        kept.append(cand)
    n = len(rows)
    families = {f: {"rows": t, "dropped": fam_drop.get(f, 0), "fraction": fam_drop.get(f, 0) / t}
                for f, t in sorted(fam_total.items())}
    report = {"split": split, "rows": n, "kept": len(kept), "dropped": n - len(kept),
              "fraction": (n - len(kept)) / n if n else 0.0, "families": families,
              "scanner_repaired": scanner_repaired,
              "dropped_row_ids_sha256": hashlib.sha256("\n".join(sorted(dropped_ids)).encode()).hexdigest(),
              "truncated": 0, "policy": "lossless verified scanner compaction + whole over-length rows dropped before subsetting; nothing truncated"}
    return kept, report


def check_length_repair(report: Dict[str, Any], *, full_training: bool, max_fraction: float = DEFAULT_MAX_FRACTION,
                        max_family_fraction: float = DEFAULT_MAX_FAMILY_FRACTION) -> Dict[str, Any]:
    """Refuse (full training) or annotate (stress only) a repair that changes the data distribution too much."""
    problems = []
    if report["fraction"] > max_fraction:
        problems.append(f"{report['split']}: {report['dropped']}/{report['rows']} rows over length "
                        f"({report['fraction']:.1%} > {max_fraction:.0%})")
    for fam, f in report["families"].items():
        if f["dropped"] == f["rows"] and f["rows"] > 0:
            problems.append(f"{report['split']}: family {fam!r} would be emptied")
        elif f["fraction"] > max_family_fraction:
            problems.append(f"{report['split']}: family {fam!r} loses {f['fraction']:.1%} > {max_family_fraction:.0%}")
    out = dict(report, max_fraction=max_fraction, max_family_fraction=max_family_fraction,
               full_training=full_training, problems=problems, accepted=not problems or not full_training)
    if problems and full_training:
        raise LengthRepairRefused("; ".join(problems))
    return out


def write_probe(dest: str | os.PathLike) -> Dict[str, Any]:
    """Exercise the checkpoint store's file operations in `dest` and clean up. Raises PermissionError / OSError (with
    the failing operation named) if any is refused; returns timings otherwise."""
    root = Path(dest)
    tag = f".vincent_write_probe_{os.getpid()}_{secrets.token_hex(4)}"
    steps: Dict[str, float] = {}
    t0 = time.perf_counter()

    def step(name, fn):
        t = time.perf_counter()
        try:
            fn()
        except OSError as e:
            raise type(e)(e.errno, f"checkpoint destination write probe failed at '{name}' in {root}: {e.strerror}") from e
        steps[name] = round(time.perf_counter() - t, 4)

    payload = secrets.token_bytes(1 << 20)
    tmp, final = root / (tag + ".tmp"), root / tag
    f1, f2 = tmp / "probe.bin", tmp / "probe.renamed"

    def write():
        with open(f1, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())

    def readback():
        if f1.read_bytes() != payload:
            raise OSError(5, "read-back differs from written bytes")

    try:
        step("mkdir_destination", lambda: root.mkdir(parents=True, exist_ok=True))
        step("mkdir_tmp_directory", lambda: tmp.mkdir())
        step("write_fsync_1MiB", write)
        step("read_back", readback)
        step("rename_file", lambda: os.replace(f1, f2))
        step("rename_directory", lambda: os.replace(tmp, final))
        step("list_directory", lambda: list(final.iterdir()))
        step("delete", lambda: shutil.rmtree(final))
    finally:
        for p in (tmp, final):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
    return {"passed": True, "destination": str(root), "steps_seconds": steps,
            "seconds": round(time.perf_counter() - t0, 3)}
