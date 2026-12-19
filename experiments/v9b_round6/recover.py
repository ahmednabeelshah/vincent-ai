"""Read-only Round 4 development evaluation for the reviewed private CPU notebook.

Never downloads a checkpoint or rebuilds a candidate. Only aggregate scores leave
this module. An unavailable arm is explicitly censored, never a zero or a tie.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from bridge.private_v9b_bundle import INPUTS, PARENT, inventory
from experiments.v9b_engine.workload import tensors
from experiments.v9b_r3.frozen_parent_diagnostic import PANEL, VOLUME, aggregate
from vincent.neural_fusion.paired_checkpoint_eval import (
    batch_greedy, build_panels, fresh_tasks, numeric_answer, score_pairs,
)
from vincent.neural_fusion.vincent_native.training_and_datasets import (
    _collate_batch, build_29_dataset_readiness_ledger, load_pinned_validation,
    load_verified_trading_corpus, normalized,
)


@dataclass(frozen=True)
class Source:
    digest: str
    # Tuples of (basename, bytes, sha256). Never take paths from a private manifest.
    parts: tuple[tuple[str, int, str], ...]


def _source(root, arm):
    docs = Path(root) / "docs/research"
    if arm == "retention":
        r = json.loads((docs / "local_round4_retention_reconstructed_10_custody.json").read_text())
        src = Source(r["manifest_declared_sha256"], tuple(
            (x["name"], x["bytes"], x["manifest_declared_sha256"]) for x in r["parts"]))
        if (r["parent_release_id"] != 484448688 or r["completed_steps"] != 10
                or src.digest != "59c338af99087e1c7b550fe761676c3bc3338e22775dae72a60a800fbbec590b"
                or [p[0] for p in src.parts] != [
                    f"Vincent-R4-retention-reconstructed-10-part-{i}.bin" for i in (1, 2, 3)]
                or [p[1] for p in src.parts] != [314572800, 314572800, 254333610]):
            raise ValueError("Retention receipt mismatch")
        return src
    if arm == "conflict":
        r = json.loads((docs / "local_round4_conflict_10.json").read_text())
        digest = r["private_recovery_sha256"]
        if (r["optimizer_steps"] != 10 or r["private_recovery_bytes"] != 883479146
                or digest != "8d7bc8e2818390a7f469ddf6c99c38c6507b620a77d24aa47146af770949fb16"):
            raise ValueError("Conflict receipt mismatch")
        # Only an intact local file was attested. This is a fixed staging name,
        # not evidence of transfer, a release or a reconstructed candidate.
        return Source(digest, (("Vincent-R4-conflict-10.pt", 883479146, digest),))
    raise ValueError("Unknown Round 4 arm")


def _locate(volume, src):
    best = 0
    directories = [volume, volume / "round4", volume / "local_round4"]
    if len(src.parts) == 3 and volume == VOLUME:
        from bridge.checkpoint_custody import VolumeStore, retention_manifest, validate, read_marker, MARKER
        store = VolumeStore()
        identity = validate(retention_manifest())
        if store.exists(identity, MARKER):
            read_marker(store, identity)
            directories.insert(0, store.path(identity))
    for directory in directories:
        if directory.is_symlink():
            raise ValueError("Linked candidate directory")
        paths = [directory / name for name, _, _ in src.parts]
        if any(p.is_symlink() or (p.exists() and not p.is_file()) for p in paths):
            raise ValueError("Unsafe candidate entry")
        best = max(best, sum(p.is_file() for p in paths))
        if best == len(paths):
            return paths, best
    return None, best


def _read(paths, src, guard):
    # Bounded in-memory snapshot avoids spilling any private bytes to scratch.
    # Load only the exact bytes just authenticated, never a reopened mutable path.
    whole = hashlib.sha256()
    with io.BytesIO() as raw:
        for path, (name, size, digest) in zip(paths, src.parts, strict=True):
            if path.name != name or path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                raise ValueError("Candidate member mismatch")
            part = hashlib.sha256()
            with path.open("rb") as stream:
                left = size
                while left:
                    guard()
                    block = stream.read(min(left, 2**20))
                    if not block:
                        raise ValueError("Truncated candidate")
                    part.update(block)
                    whole.update(block)
                    raw.write(block)
                    left -= len(block)
                if stream.read(1) or part.hexdigest() != digest:
                    raise ValueError("Candidate part hash mismatch")
        if whole.hexdigest() != src.digest:
            raise ValueError("Candidate full hash mismatch")
        guard()
        raw.seek(0)
        return torch.load(raw, weights_only=True, map_location="cpu")


def _matched_design(volume, tok):
    """Recreate the frozen selection in bridge/local_round4_conventional_10.py."""
    train, _ = load_verified_trading_corpus(volume / INPUTS / "corpus")
    val, _ = load_pinned_validation(volume / INPUTS / "validation")
    historical, meta = build_panels(train, val)
    if meta["task_sha256"] != PANEL or len(historical) != 176:
        raise ValueError("Panel identity mismatch")
    dev = fresh_tasks(seed=261219, per_family=4)
    seen = {normalized(row["prompt"]) for row in historical}
    seen.update(normalized(row["messages"][0]["content"]) for row in val)
    keys = {normalized(row["prompt"]) for row in dev}
    if len(keys) != 36 or keys & seen:
        raise ValueError("Development identity mismatch")
    seen.update(keys)
    indices = []
    for i in random.Random(261216).sample(range(len(train)), len(train)):
        messages = train[i]["messages"]
        key = normalized(messages[0]["content"])
        if key in seen:
            continue
        e = tok.encode_chat(messages, max_length=256)
        if e and 20 <= len(e["input_ids"]) <= 140 and e["prompt_tokens"] < len(e["input_ids"]) - 2:
            seen.add(key)
            indices.append(i)
            if len(indices) == 10:
                return dev, indices
    raise ValueError("Incomplete matched index set")


def _candidate(parent, state, manifest, indices):
    """Verify the original AdamW snapshot. No optimizer is stepped or resumed."""
    if (state["parent_manifest"] != manifest or state["completed_steps"] != 10
            or state["data_indices"] != indices or len(set(indices)) != 10
            or state.get("seed", 261216) != 261216):
        raise ValueError("Candidate lineage mismatch")
    gen = torch.Generator(device="cpu")
    if not torch.equal(gen.set_state(state["rng"]).get_state(), state["rng"]):
        raise ValueError("RNG mismatch")
    params = dict(parent.named_parameters())
    weights = state["model_parameters"]
    optim = state["optimizer"]
    ids = list(range(len(params)))
    if (list(weights) != list(params) or len(optim["param_groups"]) != 1
            or optim["param_groups"][0]["params"] != ids
            or optim["param_groups"][0]["lr"] != 1e-5 or set(optim["state"]) != set(ids)):
        raise ValueError("Candidate parameter map mismatch")
    # Preserve sharing of immutable int8 banks. Copy only the module graph and
    # substitute the verified tensors, never mutate the caller's FP32 parent.
    memo = {id(b): b for b in parent.buffers()}
    for i, (name, p) in enumerate(params.items()):
        w = weights[name]
        opt = optim["state"][i]
        if set(opt) != {"step", "exp_avg", "exp_avg_sq"} or float(opt["step"]) != 10:
            raise ValueError("Incomplete candidate optimizer")
        for t in (w, opt["exp_avg"], opt["exp_avg_sq"]):
            if (t.device.type != "cpu" or t.dtype != torch.float32 or t.shape != p.shape
                    or not torch.isfinite(t).all()):
                raise ValueError("Invalid candidate tensor")
        if (opt["exp_avg_sq"] < 0).any():
            raise ValueError("Invalid second moment")
        memo[id(p)] = torch.nn.Parameter(w, requires_grad=False)
    model = copy.deepcopy(parent, memo).eval()
    if tensors(model.named_parameters()) != tensors(weights.items()):
        raise ValueError("Loaded parameter mismatch")
    return model


@torch.inference_mode()
def _measure(model, tok, dev, guard):
    start = time.monotonic()
    outputs = batch_greedy(model, tok, [row["prompt"] for row in dev], max_new_tokens=64,
                           batch_size=3, progress_check=guard)
    generated = time.monotonic()
    nll, tokens = 0.0, 0
    for i in range(0, len(dev), 3):
        guard()
        rows = [tok.encode_chat([{"role": "user", "content": r["prompt"]},
                                 {"role": "assistant", "content": "ANSWER: " + str(r["expected"])}],
                                max_length=256) for r in dev[i:i+3]]
        if any(r is None for r in rows):
            raise ValueError("Unencodable development label")
        x, y = _collate_batch(rows, tok.pad_token_id)
        logits = model(x)["logits"]
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), y[:, 1:].flatten(),
                               ignore_index=-100, reduction="sum")
        nll += float(loss)
        tokens += int((y[:, 1:] != -100).sum())
    if tokens != 324 or not math.isfinite(nll):
        raise ValueError("Development CE mismatch")
    stop = {tok.eos_token_id, tok.special_to_id["<|vincent_end|>"]}
    return outputs, {
        "generation_seconds": generated - start,
        "ce_seconds": time.monotonic() - generated,
        "supervised_tokens": tokens,
        "answer_ce": nll / tokens,
        "categories": aggregate(dev, outputs, numeric_answer)["overall"],
        "length_limit": sum(row["generated_ids"][-1] not in stop for row in outputs),
    }


def _paired(dev, parent, candidate):
    report = score_pairs(dev, parent, candidate)
    return {
        **report["overall"],
        "identical_generations": sum(x["generated_ids"] == y["generated_ids"]
                                     for x, y in zip(parent, candidate, strict=True)),
        "correct_by_family": {k: v["candidate_correct"] for k, v in report["families"].items()},
    }


def _run(volume, root, model, tok, guard, arms):
    if ("GITHUB_ACTIONS" in os.environ or os.getenv("VINCENT_CPU_PROFILE") == "github-public"
            or Path(volume) != VOLUME or torch.version.cuda is not None):
        raise PermissionError("Private CPU executor only")
    volume = Path(volume)
    guard()
    if volume.is_symlink() or not volume.is_dir():
        raise ValueError("Private volume unavailable")
    result = {"status": "R4_CANDIDATE_UNAVAILABLE", "arms": {}, "optimizer_steps": 0,
              "promotion_allowed": False, "semantic_exclusion_verified": False,
              "historical_retention_tested": False, "acceptance_accessed": False}
    available = {}
    for arm in arms:
        src = _source(root, arm)
        paths, found = _locate(volume, src)
        result["arms"][arm] = {"status": "INCOMPLETE" if found else "ABSENT",
                               "members_found": found, "members_required": len(src.parts)}
        if paths:
            available[arm] = src, paths
            result["arms"][arm]["status"] = "PRESENT_UNVERIFIED"
    if not available:
        return result
    before = inventory(volume)
    params = list(model.parameters())
    if (len(before) != 16 or model.training or len(model.peer_ids) != 27
            or sum(len(p.blocks) for _, p in model.iter_peers()) != 56
            or len(params) != 395 or sum(p.numel() for p in params) != 73586059
            or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in params)
            or len(list(model.buffers())) != 256 or len(model.state_dict()) != 645
            or build_29_dataset_readiness_ledger()["total_datasets"] != 29):
        raise ValueError("Unexpected parent")
    manifest = json.loads((volume / PARENT / "provenance_manifest.json").read_text())
    dev, indices = _matched_design(volume, tok)
    parent_state = tensors(model.state_dict().items())
    frozen = tensors(model.named_buffers())
    baseline = None
    for arm, (src, paths) in available.items():
        guard()
        start = time.monotonic()
        candidate = _candidate(model, _read(paths, src, guard), manifest, indices)
        entry = result["arms"][arm]
        entry.update(status="VERIFIED", recovery_seconds=time.monotonic()-start)
        if baseline is None:
            baseline, control = _measure(model, tok, dev, guard)
            result["control"] = control
            old = _paired(dev, baseline, baseline)
            if (old["baseline_correct"] != 1 or old["baseline_parsed"] != 35
                    or old["correct_by_family"]["scanner"] != 1
                    or not math.isclose(control["answer_ce"], 2.4727614764814025, abs_tol=1e-5)):
                result["status"] = "R4_CONTROL_DRIFT"
                break
        out, metrics = _measure(candidate, tok, dev, guard)
        if tensors(candidate.named_buffers()) != frozen:
            raise ValueError("Frozen state changed")
        entry.update(status="EVALUATED", paired=_paired(dev, baseline, out), **metrics)
        del candidate
    else:
        result["status"] = ("R4_DEVELOPMENT_COMPLETE" if len(available) == len(arms)
                            else "R4_DEVELOPMENT_PARTIAL")
    guard()
    if (tensors(model.state_dict().items()) != parent_state or tensors(model.named_buffers()) != frozen
            or inventory(volume) != before):
        raise ValueError("Parent mutated")
    return result


def evaluate_available(volume, root, model, tok, guard):
    """Measure both available arms against a single fresh, matched parent."""
    return _run(volume, root, model, tok, guard, ("retention", "conflict"))


def evaluate(volume, root, model, tok, guard, arm):
    """Single-arm entry for a later newly recovered candidate only."""
    return _run(volume, root, model, tok, guard, (arm,))
