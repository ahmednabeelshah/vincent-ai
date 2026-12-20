"""Owner-directed V3.1 exploratory pilot; not an independent A0–A4 campaign.

Original algorithmic examples, no third-party corpus. No generated code is
executed. Private run makes a temporary LM-head copy, restores it exactly,
writes no checkpoint and emits aggregate development metrics only.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()

SCHEMA = "vincent-v31-owner-exploratory-v1"
PLAN = {
    "schema": SCHEMA, "purpose": "original_python_trace_and_debug_smoke_pilot",
    "train_per_family": 8, "development_per_family": 3, "retention_rows": 8,
    "steps": 16, "seed": 20261220, "batch": 16, "lr": 0.0003,
    "max_len": 140, "max_generated_tokens": 12, "max_seconds": 2400,
    "workload": "research-cpu-v1", "paid_compute": False, "gpu": False,
    "checkpoint_write_allowed": False, "promotion_allowed": False,
    "independent_claim_allowed": False,
}
FAMILIES = ("loop", "index", "debug", "branch")


@dataclass(frozen=True)
class Row:
    family: str
    split: str
    prompt: str
    answer: int
    index: int


def make_row(family, split, index):
    """Original small Python reasoning problems; answers computed without exec."""
    if split not in ("train", "development", "retention") or type(index) is not int or index < 0:
        raise ValueError("ROW_ID")
    a = index + 3
    if family == "loop":
        prompt = f"Python:\n[s=0; then loop i over range({a}), adding 2*i to s]. Final s? Reply ANSWER: integer."
        answer = a * (a - 1)
    elif family == "index":
        prompt = f"Python: xs=[{a}, {a+4}, {a+7}]. Value of xs[-2]? Reply ANSWER: integer."
        answer = a + 4
    elif family == "debug":
        prompt = f"Want sum of 1..{a}. Fix range(1, {a}) by changing its stop to what? Reply ANSWER: integer."
        answer = a + 1
    elif family == "branch":
        prompt = f"Python: x={a}; y=x//2 if x%2==0 else x+1. Value of y? Reply ANSWER: integer."
        answer = a // 2 if a % 2 == 0 else a + 1
    elif family == "retention":
        prompt = f"What is {a} plus 7? Reply ANSWER: integer."
        answer = a + 7
    else:
        raise ValueError("ROW_FAMILY")
    return Row(family, split, prompt, answer, index)


def corpus():
    train = [make_row(family, "train", n) for family in FAMILIES for n in range(8)]
    dev = [make_row(family, "development", n) for family in FAMILIES for n in range(11, 14)]
    retention = [make_row("retention", "retention", n) for n in range(8)]
    rows = train + dev + retention
    if len({r.prompt for r in rows}) != len(rows):
        raise ValueError("DUPLICATE_PROMPT")
    return train, dev, retention


def corpus_receipt():
    parts = corpus()
    return {"schema": "vincent-v31-original-corpus-v1",
            "origin": "original deterministic examples authored for this repository",
            "external_dataset_rows": 0, "train": len(parts[0]),
            "development": len(parts[1]), "retention": len(parts[2]),
            "corpus_sha256": digest([[asdict(r) for r in part] for part in parts]),
            "independent_benchmark": False}


def score(rows, texts):
    if len(rows) != len(texts) or not rows:
        raise ValueError("SCORE_LENGTH")
    by = {}
    correct = 0
    for row, text in zip(rows, texts):
        match = re.fullmatch(r"ANSWER:\s*(-?\d+)\s*", text.strip()) if isinstance(text, str) else None
        good = bool(match and int(match.group(1)) == row.answer)
        counts = by.setdefault(row.family, {"correct": 0, "n": 0})
        counts["correct"] += int(good)
        counts["n"] += 1
        correct += int(good)
    return {"correct": correct, "n": len(rows), "by_family": by}


def run_experiment(model, tok, guard):
    """Native in-memory exploratory comparison. Does not promote or persist."""
    import torch
    from vincent.learning_core.encoding import Encoder
    from vincent.learning_core.train import greedy_generate
    from .unified_native import head_feature_rows, readout_parity, train_head, head_swapped
    train, dev, retention = corpus()
    enc = Encoder(tok, "bpe", "direct", max_len=PLAN["max_len"])
    all_rows = train + dev + retention
    if any(enc.example(row) is None for row in all_rows):
        raise ValueError("EXAMPLE_CONTEXT_LIMIT")

    def evaluate(rows):
        out = []
        for i in range(0, len(rows), 4):
            guard()
            out.extend(greedy_generate(model, enc, rows[i:i+4],
                                      PLAN["max_generated_tokens"], batch=4))
        return score(rows, out)

    w0 = model.lm_head.weight.detach().clone()
    # Preserve model mode, parent weights and RNG. All optimization is on a copy.
    mode = model.training
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(PLAN["seed"])
            baseline = {"development": evaluate(dev), "retention": evaluate(retention)}
            h, y = head_feature_rows(model, enc, train, guard, batch=4)
            readout_parity(model, enc, train, h)
            guard()
            w = train_head(w0, h, y, steps=PLAN["steps"], lr=PLAN["lr"],
                           bs=PLAN["batch"], seed=PLAN["seed"])
            guard()
            with head_swapped(model, w):
                candidate = {"development": evaluate(dev), "retention": evaluate(retention)}
            if not torch.equal(model.lm_head.weight, w0):
                raise ValueError("PARENT_HEAD_DRIFT")
    finally:
        model.train(mode)
        if not torch.equal(model.lm_head.weight, w0):
            raise ValueError("PARENT_HEAD_DRIFT")
    return {"baseline": baseline, "candidate": candidate,
            "optimizer_steps": PLAN["steps"], "corpus": corpus_receipt(),
            "scope": "owner_exploratory_code_trace_and_debug_integer_answers",
            "independent_claim_allowed": False, "promotion_allowed": False}


def private_child(root, deadline):
    """Provider-admitted private notebook only; no direct job or network call."""
    from experiments.v9b_round7_pilot.admit import private, VOLUME, require
    private()
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and root.stat().st_uid == os.geteuid(), "scratch")
    result = {"status": "HOLD", "optimizer_steps": 0, "actual_model": False,
              "promotion_allowed": False, "remote_bytes_written": 0}
    try:
        from experiments.v9b_round7_pilot.runtime import preflight_unified_actual
        result["stage"] = "PREFLIGHT"
        require(preflight_unified_actual() == 4, "cpu runtime")
        import torch
        from bridge.private_v9b_bundle import PARENT, inventory
        from experiments.v9b_engine.resources import available_memory
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        from .unified_native_child import semantic_inventory, TOPOLOGY
        torch.set_num_threads(4)

        def guard(ram=1024**3):
            require(time.monotonic() < deadline and available_memory() >= ram, "resource envelope")

        result["stage"] = "LOAD"
        before = inventory(VOLUME)
        require(len(before) == 16, "immutable inventory")
        guard(6 * 1024**3)
        model, tok, _ = restore_expanded_checkpoint(VOLUME / PARENT)
        counts = semantic_inventory(model)
        require(counts == {"parameters": TOPOLOGY["parameters"], "persistent": TOPOLOGY["persistent"],
                           "semantic": TOPOLOGY["semantic"], "peer_banks": TOPOLOGY["peers"],
                           "expansion_blocks": TOPOLOGY["blocks"]}, "parent topology")
        require(PLAN["max_len"] <= model.max_seq_len, "context")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        result["actual_model"] = True
        result["stage"] = "RUN"
        metrics = run_experiment(model, tok, guard)
        require(inventory(VOLUME) == before, "parent volume changed")
        result.update(status="COMPLETE", stage="COMPLETE", parent_unchanged=True,
                      optimizer_steps=metrics["optimizer_steps"], inventory=counts, metrics=metrics)
    except BaseException as exc:
        result["error_type"] = type(exc).__name__
        raise
    finally:
        (root / "owner_exploratory.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    private_child(Path(sys.argv[1]), float(sys.argv[2]))
