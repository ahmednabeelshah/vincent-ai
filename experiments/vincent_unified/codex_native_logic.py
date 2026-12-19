"""Engine free logic for the Codex native bank dispatch diagnostic caller.

The diagnostic itself is Codex's `native_diagnostic.py`, vendored byte for byte (see codex_native_diagnostic.lock.json) and
loaded by path so no other Codex module is imported. This module supplies only what that file says it does not embed: the
loader semantics, the development rows, the custody callback contract and the pre registered knobs.

Loader semantics, measured on the real parent by an earlier actual run (Databricks run 483505606876988, actual-step-terminal.json):
    restore_expanded_checkpoint        -> 395 parameter tensors, 73,586,059 parameters (int8 weights are buffers)
    promote_disposable on that graph   -> +125 tensors, +543,840,384 coefficients, 520 tensors, 617,426,443 in total
The diagnostic requires the second state. The restored graph is never passed to it.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import torch

from experiments.vincent_unified import unified_native as U
from vincent.learning_core.encoding import Encoder

HERE = Path(__file__).resolve().parent
DIAGNOSTIC_FILE = HERE / "codex_native_diagnostic.py"
# Codex branch research/codex-adaptive-neural-intelligence at e15b41879a89d73a1938bf409f67b4f3b696b835,
# path vincent/research/codex_adaptive/native_diagnostic.py.
DIAGNOSTIC_BLOB_SHA1 = "24320c937d2036135833818b4858c5fa057a1bff"
DIAGNOSTIC_SHA256 = "c643dec237fcd060c2dc520bcfe52d32c67727db580d1c31eb375604e7b0a4af"

RESTORED = dict(peers=27, blocks=56, tensors=395, parameters=73586059)
PROMOTED = dict(existing=73586059, added=543840384, added_tensors=125, total=617426443, tensors=520)
# Pre registered before any run. A reviewer may change them, which changes every digest.
DEFAULTS = dict(per_family=3, max_len=140, k=2, positions=2, counterfactual_layers=4, atol=1e-4, rtol=1e-4,
                max_seconds=10800)
FLAGS = dict(actual_model_claim_allowed=False, promotion_allowed=False, remote_bytes_written=0, optimizer_steps=0)


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def load_diagnostic():
    """Load the vendored Codex module by path after proving it is the reviewed bytes."""
    data = DIAGNOSTIC_FILE.read_bytes()
    require(blob_sha1(data) == DIAGNOSTIC_BLOB_SHA1 and hashlib.sha256(data).hexdigest() == DIAGNOSTIC_SHA256,
            "vendored diagnostic bytes")
    spec = importlib.util.spec_from_file_location("codex_native_diagnostic_vendored", DIAGNOSTIC_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def restored_inventory(model, blocks_of: Callable) -> dict:
    params = list(model.parameters())
    return dict(peers=len(model.peer_ids), blocks=blocks_of(model), tensors=len(params),
                parameters=sum(p.numel() for p in params))


def check_restored(model, blocks_of: Callable, expect: dict = RESTORED) -> dict:
    inv = restored_inventory(model, blocks_of)
    require(inv == expect, "restored topology")
    return inv


def promote_checked(model, promote: Callable, expect: dict = PROMOTED) -> dict:
    """Promote a disposable graph and prove the full FP32 inventory the diagnostic demands."""
    report = promote(model)
    params = list(model.parameters())
    got = dict(existing=report["existing"], added=report["added"], added_tensors=report["added_tensors"],
               total=report["total"], tensors=len(params))
    require(got == expect and sum(p.numel() for p in params) == expect["total"], "promoted inventory")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return got


def build_rows(tok, diag, vocab_size: int, per_family: int, max_len: int, positions: int = 2) -> Tuple[list, dict]:
    """Causal next token rows from the verified learning-core test panel.

    The prompt, the response and therefore every target token come from a verified oracle solution. For each task the first
    supervised response position and the median one are used. These are the same tasks as the Claude baseline panel, so the
    inputs are shared. The metric is next token log probability, which is not exact match and is never compared with it.
    """
    require(positions in (1, 2), "positions")
    enc = Encoder(tok, "bpe", "direct", max_len=max_len)
    rows, meta, seen = [], [], set()
    skipped = 0
    for task in U.build_panel(per_family):
        ex = enc.example(task)
        if ex is None:
            skipped += 1
            continue
        ids, labels = ex["input_ids"], ex["labels"]
        sup = [i for i, v in enumerate(labels) if v != -100]
        require(bool(sup) and sup[0] == ex["prompt_tokens"] and all(labels[i] == ids[i] for i in sup), "supervision boundary")
        picks = [sup[0]] if positions == 1 else sorted({sup[0], sup[len(sup) // 2]})
        for p in picks:
            key = (tuple(ids[:p]), ids[p])
            if key in seen:
                continue
            seen.add(key)
            x = torch.tensor([ids[:p]], dtype=torch.long)
            require(0 <= ids[p] < vocab_size and bool((x < vocab_size).all()), "token range")
            rows.append(diag.DiagnosticRow(prompt_ids=x, target_token=int(ids[p])))
            meta.append(dict(family=task.family, sid=task.sid, position=p,
                             row_sha256=hashlib.sha256(repr(key).encode()).hexdigest()[:16]))
    require(bool(rows), "no rows")
    summary = dict(rows=len(rows), skipped_too_long=skipped, families=sorted({m["family"] for m in meta}),
                   set_sha256=hashlib.sha256("".join(m["row_sha256"] for m in meta).encode()).hexdigest())
    return rows, summary


def slots_for(model, layers: int) -> List[Tuple[int, int]]:
    """First bank of each of the first `layers` layers. Derived from the loaded topology, never typed."""
    return [(i, 0) for i in range(min(layers, len(model.layers)))]


def diagnostic_kwargs(model, cfg: dict, guard: Callable[[], None]) -> dict:
    return dict(k=cfg["k"], counterfactual_slots=slots_for(model, cfg["counterfactual_layers"]),
                atol=cfg["atol"], rtol=cfg["rtol"], guard=guard)


def sanitize(result: dict) -> dict:
    """The diagnostic returns counts and rates only. Keep that true and add the standing flags."""
    out = dict(result)
    out.update(FLAGS)
    require(out.get("optimizer_steps") == 0 and out.get("promotion_allowed") is False, "diagnostic flags")
    return out


def custody_identity(inventory_fn: Callable, volume, manifest: str, before) -> Callable[[], str]:
    """Callback for run_private_diagnostic: the pinned manifest digest while the volume inventory is unchanged, else zeros."""
    def check() -> str:
        return manifest if inventory_fn(volume) == before else "0" * 64
    return check
