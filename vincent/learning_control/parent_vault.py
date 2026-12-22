"""Where training reads the parent from. The vault is a separate volume holding a copy of the pinned parent files, on which the training identity has
READ VOLUME only, so Unity Catalog itself refuses writes. Unity Catalog grants are per volume: the original volume must stay writable for other
workloads, which is why enforcement uses a separate copy. The caller still verifies the pinned inventory of whatever root is returned.

The write test only ever creates a new, uniquely named file inside the vault (never an existing file, never the original volume) and removes it if the
write unexpectedly succeeds."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, Tuple

VAULT = Path("/Volumes/workspace/default/vincent_parent_readonly")


def write_denied(root: Path) -> bool:
    probe = Path(root) / f".write_probe_{uuid.uuid4().hex}"
    try:
        with probe.open("xb") as fh:
            fh.write(b"probe")
    except OSError:
        return True
    finally:
        try:
            probe.unlink()
        except OSError:
            pass
    return False


def parent_source(original: Path, vault: Path = VAULT, *, require: bool = False) -> Tuple[Path, Dict[str, int]]:
    """The vault when it exists and this identity cannot write to it; otherwise the original volume, or PermissionError when a vault is required."""
    present = Path(vault).is_dir() and any(Path(vault).iterdir())
    denied = present and write_denied(vault)
    facts = {"parent_vault_present": int(present), "parent_vault_write_denied": int(denied), "parent_from_vault": int(denied)}
    if denied:
        return Path(vault), facts
    if require:
        raise PermissionError("read only parent vault not available")
    return Path(original), facts
