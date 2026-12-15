# Databricks notebook source
"""Independent V10 CPU diagnostics. This notebook reads private inputs and emits aggregates."""

import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from collections import Counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "vincent/neural_fusion/v10_diagnostics.py").is_file()), None)
if ROOT is None:
    raise RuntimeError("Open the immutable Vincent Git checkout")
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from vincent.neural_fusion.expanded_fusion import PeerBlockBank, restore_expanded_checkpoint
from vincent.neural_fusion.paired_checkpoint_eval import (
    V7_MANIFEST, batch_greedy, build_panels, canonical_hash, verified_checkpoint,
)
from vincent.neural_fusion.v8_progressive import prepare_replay, training_rows
from vincent.neural_fusion.v10_cpu_recovery import CANDIDATE, SOURCE_ID, original_readonly_class
from vincent.neural_fusion.v10_curriculum import OPS, training_curriculum
from vincent.neural_fusion.v10_diagnostics import (
    cached_outputs, compare_models, curriculum_quality, edit_parameters, exact_ascii_operand_tags, gradient_summary,
    grouped_gradients, masked_router_balance, measure_routing, paired_counts, parameter_group, replay_audit,
    score_outputs, uniform_routing,
)
from vincent.neural_fusion.v10_fusion import ReasoningAuxHeads, v10_loss
from vincent.neural_fusion.v10_joint import _collate
from vincent.neural_fusion.v10_resume import Budget, StagePaused, Store, digest, file_sha
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.neural_fusion.vincent_native.training_and_datasets import (
    load_pinned_validation, load_verified_trading_corpus,
)

VOLUME = Path("/Volumes/workspace/default/vincent_checkpoints")
RECOVERY = VOLUME / "native_sampled_functional_fusion_v10_bounded_v2"
V9B = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
PARENTS = {
    "v7": ("native_sampled_all_peer_expansion_v7", V7_MANIFEST),
    "v8": ("native_sampled_progressive_v8", "d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1"),
    "v9": ("native_sampled_retention_v9", "4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd"),
    "v9b": ("native_sampled_recovery_v9b", V9B),
}
CHECKPOINT_BLOCK_COUNTS = {V7_MANIFEST: 29, V9B: 56, CANDIDATE: 56}
PROFILES = ("cache", "data", "restore", "layers", "peers", "decode", "gradients", "snapshot")
SOURCE_PATHS = ["notebooks/51_vincent_v10_resumable.py","vincent/neural_fusion/v10_resume.py",
        "vincent/neural_fusion/v10_joint.py","vincent/neural_fusion/v10_fusion.py",
        "vincent/neural_fusion/v10_curriculum.py","vincent/neural_fusion/v10_fresh_eval.py",
        "vincent/neural_fusion/v10_acceptance.py","vincent/neural_fusion/paired_checkpoint_eval.py",
        "vincent/neural_fusion/v9_retention.py","vincent/neural_fusion/v8_progressive.py",
        "vincent/neural_fusion/all_peer_expansion.py","vincent/neural_fusion/expanded_fusion.py",
        "vincent/neural_fusion/vincent_native/functional_verification.py",
        "vincent/neural_fusion/vincent_native/pilot_acceptance.py",
        "vincent/neural_fusion/vincent_native/training_and_datasets.py"]
ReadOnly = original_readonly_class(Store)


def assert_source_pin():
    if digest({p: file_sha(ROOT / p) for p in SOURCE_PATHS}) != SOURCE_ID:
        raise ValueError("Original training source differs from its execution pin")


def checked_path(path):
    if not path.is_relative_to(VOLUME) or any(p.is_symlink() for p in (path, *path.parents) if p != p.parent):
        raise ValueError("Invalid checkpoint or input path")
    return path


def read_pinned(path, expected, limit=2 * 1024**2):
    checked_path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= limit or file_sha(path) != expected:
        raise ValueError("Pinned metadata readback failed")
    return json.loads(path.read_text())


def trained_context():
    store = ReadOnly(checked_path(RECOVERY / "training"),
                     dict(source=SOURCE_ID, parent=V9B, prior={k: v[1] for k, v in PARENTS.items()}, steps=1024))
    receipt = store.get_json("trained")
    if (not receipt or receipt["checkpoint_manifest_sha256"] != CANDIDATE
            or receipt["training"]["complete"] is not True or receipt["training"]["steps"] != 1024
            or receipt["checkpoint"]["manifest_sha256"] != CANDIDATE
            or store.get_json("input-identity") != {"sha256": receipt["data_identity"]}):
        raise ValueError("Training completion or data identity mismatch")
    path = checked_path(Path(receipt["checkpoint"]["path"]))
    if path.parent != RECOVERY / "candidates" or not re.fullmatch(r"[0-9a-f]{32}", path.name):
        raise ValueError("Unexpected completed candidate")
    return store, receipt, path


def tokenizer_for(path):
    manifest = read_pinned(path / "provenance_manifest.json", CANDIDATE)
    read_pinned(path / "tokenizer.json", manifest["tokenizer_file_sha256"])
    return VincentNeutralTokenizer.load(path / "tokenizer.json")


def build_context(tok, receipt):
    inputs = checked_path(VOLUME / "native_unification_inputs_v2")
    train, _ = load_verified_trading_corpus(inputs / "corpus")
    val, _ = load_pinned_validation(inputs / "validation")
    tasks, _ = build_panels(train, val)
    groups, _, _, _ = prepare_replay(tok, train, val)
    replay = [r for k in sorted(groups) for r in groups[k]]
    forbidden = [r["messages"][0]["content"] for r in train + val + training_rows()]
    forbidden += [t["prompt"] for t in tasks]
    rng = random.Random(261219)
    for i in range(256):
        a, b = 1100 + i, rng.randrange(1000, 1600)
        if i < 128:
            forbidden.append(f"Subtract {a} from {b}. Show the expression then the answer.")
        else:
            fee = rng.randrange(1, 20)
            forbidden.append(f"A fictional trade earns {a} per unit on {b} units with total fees {fee}. Show the net profit expression then the answer.")
    curriculum, prov = training_curriculum(forbidden, n=8192)
    if digest(dict(curriculum=curriculum, replay=replay, tasks=tasks, tokenizer=tok.sha256())) != receipt["data_identity"]:
        raise ValueError("Reconstructed training data differs from the completed run")
    old = read_pinned(VOLUME / "native_sampled_v7_paired_quality_v1" / "paired-report.json",
                      "83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa")
    prior = {item["id"]: item for item in old["details"]}
    if (len(tasks) != 176 or len(prior) != 176 or set(prior) != {t["id"] for t in tasks}
            or old["provenance"]["task_sha256"] != canonical_hash(tasks)):
        raise ValueError("Fixed panel identity mismatch")
    return tasks, prior, replay, curriculum, prov


def original_eval_store(receipt):
    return ReadOnly(checked_path(RECOVERY / "evaluation"),
                    dict(source=SOURCE_ID, data=receipt["data_identity"], candidate=CANDIDATE,
                         seed=receipt["heldout_seed"]))


def fresh_panel(journal):
    payload = journal.get_json("fresh-panel")
    if payload is None:
        return None
    tasks, provenance = payload
    ids = {t["id"] for t in tasks}
    if len(ids) != 168 or len(tasks) != 168 or sorted(Counter(t["family"] for t in tasks).values()) != [24] * 7:
        raise ValueError("Unexpected fresh-panel coverage")
    return tasks


def cache_report(tok, journal, fixed, prior, result, check):
    result["original_gpu_progress"] = journal.progress()
    outputs = cached_outputs(journal, "fixed", tok, fixed, check)
    result["fixed"], _ = score_outputs(fixed, outputs, prior=prior)
    tasks = fresh_panel(journal)
    if tasks is None:
        result["fresh"] = {"available": False}
        return
    result["fresh"] = {}
    for version in ("v10", *PARENTS):
        outputs = cached_outputs(journal, f"fresh-{version}", tok, tasks, check)
        result["fresh"][version], _ = score_outputs(tasks, outputs)
    # Original correctness-only reversions can hide changed text or IDs.
    result["gpu_ablation_restore"] = {}
    intact = cached_outputs(journal, "fresh-v10", tok, tasks, check)
    for name in ("restore-blocks", "restore-all"):
        outputs = cached_outputs(journal, name, tok, tasks, check)
        common = intact.keys() & outputs.keys()
        result["gpu_ablation_restore"][name] = {
            "compared": len(common),
            "exact_tokens_and_text": sum(intact[i] == outputs[i] for i in common),
        }


def encoded_curriculum(store, start, check):
    check("encoded_curriculum")
    rows = store.get_json(f"curriculum-{start:04d}")
    if rows is None or len(rows) != 128:
        raise ValueError("Incomplete historical curriculum cache")
    return rows


def data_report(tok, store, replay, curriculum, prov, check):
    encoded = [row for start in range(0, len(curriculum), 128)
               for row in encoded_curriculum(store, start, check)]
    result = replay_audit(replay, curriculum, encoded)
    result["curriculum_provenance"] = prov
    result["curriculum_quality"] = curriculum_quality(curriculum)
    offsets = Counter(rows=len(curriculum), rows_differing=0, token_tags_differing=0,
                      legacy_missed_operand_tokens=0, legacy_false_operand_tokens=0)
    for i, (task, row) in enumerate(zip(curriculum, encoded)):
        if i % 128 == 0:
            check("operand_tag_oracle")
        if row["op"] != task["op"]:
            raise ValueError("Encoded operation label mismatch")
        exact = exact_ascii_operand_tags(tok, task, row)
        if len(row["tags"]) != len(exact):
            raise ValueError("Historical operand tag length mismatch")
        offsets.update(rows_differing=int(exact != row["tags"]),
                       token_tags_differing=sum(a != b for a, b in zip(exact, row["tags"])),
                       legacy_missed_operand_tokens=sum(a > 0 and b <= 0 for a, b in zip(exact, row["tags"])),
                       legacy_false_operand_tokens=sum(a <= 0 and b > 0 for a, b in zip(exact, row["tags"])))
    result["operand_tag_oracle"] = offsets
    return result


def load_model(path, expected, tok, check):
    check("checkpoint_readback")
    checked_path(path)
    manifest = verified_checkpoint(path, expected)
    model, actual_tok, restored = restore_expanded_checkpoint(path)
    if (actual_tok.sha256() != tok.sha256() or model.vocab_size != tok.vocab_size
            or model.embed.weight.shape != model.lm_head.weight.shape
            or model.embed.weight.data_ptr() == model.lm_head.weight.data_ptr()
            or restored != manifest or len(model.peer_ids) != 27 or model.max_seq_len != 512
            or sum(len(bank.blocks) for _, bank in model.iter_peers() if isinstance(bank, PeerBlockBank))
            != CHECKPOINT_BLOCK_COUNTS[expected]):
        raise ValueError("Checkpoint/tokenizer/untied output head inventory mismatch")
    return model.eval().requires_grad_(False)


def selected_tasks(fixed, prior, fresh):
    # Stable ID-based selection; no candidate outcomes are used.
    scanner = sorted((t for t in fixed if t["family"] == "scanner"), key=lambda t: t["id"])
    other = sorted((t for t in fixed if t["family"] != "scanner"), key=lambda t: t["id"])
    correct = lambda task: prior[task["id"]]["candidate_correct"]
    retained = [t for t in scanner if correct(t)][:2] + [t for t in other if correct(t)][:2]
    controls = [t for t in scanner if not correct(t)][:2] + [t for t in other if not correct(t)][:2]
    fresh_first = {}
    for task in sorted(fresh or (), key=lambda t: t["id"]):
        fresh_first.setdefault(task["family"], dict(task, panel="fresh"))
    return retained + controls, list(fresh_first.values())


def target_batch(model, tok, tasks):
    rows = []
    for task in tasks:
        prompt = [{"role": "user", "content": task["prompt"]}]
        answer = {"role": "assistant", "content": "ANSWER: " + task["expected"]}
        row = tok.encode_chat(prompt + [answer], max_length=model.max_seq_len)
        if row is None:
            raise ValueError("Diagnostic target exceeds context")
        prefix = tok.encode(tok.render_chat(prompt, add_generation_prompt=True))
        if prefix != row["input_ids"][:row["prompt_tokens"]]:
            raise ValueError("Diagnostic assistant prefix drift")
        rows.append(row)
    x, labels, _ = _collate(rows, tok.pad_token_id, torch.device("cpu"))
    return x, labels


@torch.inference_mode()
def target_metrics(model, tok, tasks, check, *, routing=False):
    nll, hits, stops, fingerprints, routes = [], [], [], [], []
    for i in range(0, len(tasks), 3):
        check("teacher_forced_forward")
        x, y = target_batch(model, tok, tasks[i:i + 3])
        target = y[:, 1:]
        mask = target != -100
        router_mask = F.pad(mask, (0, 1), value=False)
        if routing:
            with measure_routing(model, router_mask) as report:
                logits = model(x)["logits"][:, :-1].float()
            routes.append(report)
        else:
            logits = model(x)["logits"][:, :-1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite diagnostic logits")
        losses = F.cross_entropy(logits.transpose(1, 2), target, ignore_index=-100, reduction="none")
        nll.extend((losses.sum(-1) / mask.sum(-1)).tolist())
        for j, positions in enumerate(mask):
            selected = logits[j, positions]
            gold = target[j, positions]
            hits.append(float((selected.argmax(-1) == gold).float().mean()))
            first = selected[0].softmax(-1)
            stops.append(float(first[tok.eos_token_id] + first[tok.special_to_id["<|vincent_end|>"]]))
            fingerprints.append(selected.clone())
    return {"nll": nll, "token_accuracy": hits, "first_stop_probability": stops,
            "routes_by_batch": routes, "logits": fingerprints}


def metric_delta(tasks, value, baseline):
    result = {}
    groups = {"all": list(range(len(tasks))), "scanner": [i for i, t in enumerate(tasks) if t["family"] == "scanner"],
              "fixed": [i for i, t in enumerate(tasks) if t["panel"] != "fresh"],
              "fresh": [i for i, t in enumerate(tasks) if t["panel"] == "fresh"]}
    for group, indices in groups.items():
        if indices:
            result[group] = {"n": len(indices)}
            for metric in ("nll", "token_accuracy", "first_stop_probability"):
                scores = [value[metric][i] for i in indices]
                delta = [value[metric][i] - baseline[metric][i] for i in indices]
                result[group][metric] = sum(scores) / len(indices)
                result[group][metric + "_delta"] = sum(delta) / len(indices)
    return result


def intervention_grid(model, parent, profile, layer, anchor_routes):
    own, old = dict(model.named_parameters()), dict(parent.named_parameters())
    restore = lambda condition: [(k, (v, old[k])) for k, v in own.items() if condition(k)]
    banks = list(model.iter_peers())
    zero = lambda selected, base: [(f"{bank.repo}/gains", (bank.gains, None)) for _, bank in selected] + (
        [(f"{bank.repo}/base", (bank.branch_scale, None)) for _, bank in selected] if base else [])
    grid = {}
    group = {
        "parent_output_head": {"lm_head"},
        "parent_embedding": {"embed"},
        "parent_final_norm": {"final_norm"},
        "parent_bridges_and_gains": {"bridge", "gain", "peer_other"},
        "parent_routers": {"router"},
        "parent_trunk": {"layer_trunk", "embed", "final_norm", "lm_head"},
    }
    if profile in ("restore", "decode"):
        keep = group if profile == "restore" else ("parent_output_head", "parent_trunk", "parent_bridges_and_gains", "parent_routers")
        grid.update({name: restore(lambda k: parameter_group(k) in group[name]) for name in keep})
        grid["no_expansion_blocks"] = zero(banks, False)
        if profile == "restore":
            grid["no_peer_residuals"] = zero(banks, True)
            grid["uniform_routing"] = []
    elif profile == "layers":
        prefix = f"layers.{layer}."
        for name, condition in {
            "all": lambda k: True,
            "trunk": lambda k: parameter_group(k) == "layer_trunk",
            "router": lambda k: parameter_group(k) == "router",
            "peer": lambda k: ".peers." in k,
        }.items():
            grid[f"parent_layer_{layer}_{name}"] = restore(lambda k: k.startswith(prefix) and condition(k))
    else:
        selected = [(i, bank) for i, bank in banks if i == layer]
        weights = anchor_routes[0][str(layer)].get("mean_gates", {})
        selected.sort(key=lambda pair: (-weights.get(pair[1].repo, 0.0), pair[1].repo))
        # The top two are selected by measured gate mass, not by validation outcomes.
        first = selected[:1]
        second = selected[1:2]
        grid["drop_top_peer"] = zero(first, True)
        if second:
            grid["drop_second_peer"] = zero(second, True)
            grid["drop_both_peers"] = zero(first + second, True)
        grid["drop_layer_peers"] = zero(selected, True)
        grid["drop_layer_expansion"] = zero(selected, False)
    return grid


def decode_diagnostics(model, tok, tasks, prior, check):
    prompts = [task["prompt"] for task in tasks]
    values = batch_greedy(model, tok, prompts, batch_size=2,
                          progress_check=lambda: check("bounded_greedy"))
    singles = [model.generate(tok, prompt, max_new_tokens=64, temperature=0.0)
               for prompt in prompts[:1]]
    parity = all(all(a[k] == b[k] for k in ("generated_ids", "generated_text"))
                 for a, b in zip(values, singles))
    outputs = {t["id"]: o for t, o in zip(tasks, values)}
    metrics, correct = score_outputs(tasks, outputs, prior=prior)
    metrics.update(single_batch_exact_parity=parity,
                   invalid_utf8_replies=sum("\ufffd" in r["generated_text"] for r in values),
                   early_stop_first_token=sum(len(o["generated_ids"]) == 1 for o in values),
                   token_limit_hits=sum(len(o["generated_ids"]) == 64 for o in values))
    return metrics, correct, values


def restoration_report(model, parent, tok, fixed, fresh, prior, journal, all_fixed, profile, layer, result, check):
    if not 0 <= layer < len(model.layers):
        raise ValueError("Layer index exceeds checkpoint configuration")
    if profile == "restore":
        result["checkpoint_tensor_comparison"] = compare_models(model, parent, check)
    elif model.config != parent.config:
        raise ValueError("Parent architecture differs")
    result["layer_count"] = len(model.layers)
    tests = fixed[:2] + fixed[4:6] if profile == "decode" else fixed + fresh
    result["probe_item_set_sha256"] = canonical_hash([t["id"] for t in tests])
    intact = target_metrics(model, tok, tests, check, routing=True)
    result["cpu_v10"] = metric_delta(tests, intact, intact)
    v9b = target_metrics(parent, tok, tests, check, routing=True)
    result["cpu_v9b"] = metric_delta(tests, v9b, intact)
    result["routing"] = {"v9b": v9b["routes_by_batch"], "v10": intact["routes_by_batch"]}
    if profile == "decode":
        original, original_flags, original_values = decode_diagnostics(model, tok, tests, prior, check)
        result["cpu_v10_decode"] = original
        parent_score, parent_flags, _ = decode_diagnostics(parent, tok, tests, prior, check)
        result["cpu_v9b_decode"] = parent_score
        result["cpu_v9b_vs_v10_decode"] = paired_counts(parent_flags, original_flags)
        pinned = cached_outputs(journal, "fixed", tok, all_fixed, check)
        comparable = [(original_values[i], pinned[t["id"]]) for i, t in enumerate(tests) if t["id"] in pinned]
        result["cpu_gpu_intact_sample"] = {"compared": len(comparable), "exact": sum(a == b for a, b in comparable)}
    result["interventions"] = {}
    grid = intervention_grid(model, parent, profile, layer, intact["routes_by_batch"])
    for name, replacements in grid.items():
        check(name)
        with edit_parameters(replacements) as count, uniform_routing(model, name == "uniform_routing"):
            changed = target_metrics(model, tok, tests, check)
            summary = {"substituted_tensors": count, "teacher_forced": metric_delta(tests, changed, intact)}
            if profile == "decode":
                summary["decode"], flags, _ = decode_diagnostics(model, tok, tests, prior, check)
                summary["paired_vs_v10"] = paired_counts(flags, original_flags)
        # Repeat the identical forward after every intervention before reporting it.
        after = target_metrics(model, tok, tests, check)
        if not all(torch.equal(a, b) for a, b in zip(after["logits"], intact["logits"])):
            raise ValueError("Exact post-intervention logit restoration failed")
        result["interventions"][name] = dict(summary, exact_logit_reversion=True)


def gradient_report(tok, store, path, replay, curriculum, layer, result, check):
    short_replay = [min((row for row in replay if row["source_kind"] == kind),
                        key=lambda row: len(row["input_ids"])) for kind in sorted({r["source_kind"] for r in replay})]
    short_curriculum = sorted(encoded_curriculum(store, 0, check), key=lambda row: len(row["input_ids"]))
    a = short_curriculum[0]
    b = next(row for row in short_curriculum if row["op"] != a["op"])
    rows = short_replay + [a, b]
    x, labels, tags = _collate(rows, tok.pad_token_id, torch.device("cpu"))
    if x.shape[0] != 4 or x.shape[1] > 192:
        raise ValueError("Gradient probe exceeds reviewed four-row/192-token cap")
    teacher_name, teacher_pin = PARENTS["v7"]
    teacher = load_model(VOLUME / teacher_name, teacher_pin, tok, check)
    with torch.no_grad():
        parent_logits = teacher(x[:2])["logits"]
    del teacher
    gc.collect()
    model = load_model(path, CANDIDATE, tok, check)
    if not 0 <= layer < len(model.layers):
        raise ValueError("Gradient probe layer outside checkpoint")
    chosen = {}
    for name, tensor in model.named_parameters():
        group = parameter_group(name)
        if name.startswith(("embed.", "final_norm.", "lm_head.", f"layers.{layer}.")) and group not in chosen:
            chosen[group] = (name, tensor.requires_grad_(True))
    parameters = dict(chosen.values())
    torch.manual_seed(261232)
    aux = ReasoningAuxHeads(model.d_model, n_ops=len(OPS), max_operands=3)
    check("gradient_forward")
    real = torch.arange(x.shape[1])[None, :] < torch.tensor([len(row["input_ids"]) for row in rows])[:, None]
    out, masked_router = masked_router_balance(model, x, real)
    target = F.pad(labels[:, 1:], (0, 1), value=-100)
    logits = out["logits"]
    replay_mask = torch.tensor([True, True, False, False])
    full_teacher = torch.zeros_like(logits)
    full_teacher[:2] = parent_logits
    aux_outputs = aux(out["hidden"][2:].float(), tags[2:] != -100)
    op = torch.tensor([r["op"] for r in rows[2:]])
    aux_loss = ReasoningAuxHeads.loss(aux_outputs, op, tags[2:])
    ce = lambda values, targets: F.cross_entropy(values.flatten(0, 1), targets.flatten(), ignore_index=-100)
    replay_share = (target[:2] != -100).sum() / (target != -100).sum()
    replay_ce = ce(logits[:2], target[:2]) * replay_share
    curriculum_ce = ce(logits[2:], target[2:]) * (1 - replay_share)
    replay_only = ce(logits, target)
    with_kl = v10_loss(logits, target, parent_logits=full_teacher, replay_mask=replay_mask)["loss"]
    kl_weighted = with_kl - replay_only
    components = {"joint_ce_replay_term": replay_ce, "joint_ce_curriculum_term": curriculum_ce,
                  "weighted_kl": kl_weighted, "weighted_aux_ce_proxy": 0.3 * aux_loss,
                  "weighted_router": 0.01 * out["aux_loss"],
                  "weighted_router_pad_masked": 0.01 * masked_router}
    result["probe"] = {"parameters": sorted(parameters), "layer": layer, "rows": len(rows),
                       "padded_tokens": int(sum(x.shape[1] - len(row["input_ids"]) for row in rows)),
                       "supervised_tokens": (target != -100).sum(-1).tolist(),
                       "joint_ce_replay_token_share": float(replay_share),
                       "aux_head": "fresh deterministic initialization, historical head in snapshot profile"}
    check("gradient_replay_ce")
    reference = grouped_gradients(replay_ce, parameters)
    result["gradients_vs_replay_ce"] = {}
    for name, component in components.items():
        check("gradient_" + name)
        gradients = grouped_gradients(component, parameters)
        result["gradients_vs_replay_ce"][name] = {"weighted_loss": float(component.detach()),
                                                 "groups": gradient_summary(reference, gradients)}
    kl_grad = torch.autograd.grad(kl_weighted, logits, allow_unused=False)[0]
    result["weighted_kl_nonzero_outside_replay_targets"] = int(torch.count_nonzero(
        kl_grad[~((target != -100) & replay_mask[:, None])]))
    result["parameter_gradient_scope"] = "one representative tensor per parameter group; no optimizer transition"


def snapshot_report(store, check):
    check("final_snapshot")
    snap = store._get("step-1024", 1024**3)
    if snap is None:
        raise ValueError("Final training snapshot is missing")
    state = torch.load(snap, map_location="cpu", weights_only=True)
    if state["next_step"] != 1024 or len(state["history"]) != 1024:
        raise ValueError("Final history or optimizer position mismatch")
    moments = state["optimizer"]["state"]
    groups = {}
    for group in state["optimizer"]["param_groups"]:
        check("optimizer_group")
        steps = Counter(int(moments[key]["step"]) for key in group["params"] if key in moments)
        groups[group["name"]] = {"final_lr": group["lr"], "optimizer_step_counts": steps,
                                 "parameters_without_state": sum(key not in moments for key in group["params"])}
    # Check exact snapshot-to-candidate trainable tensor equality separately
    # from stored-file byte integrity and the historic short reload probe.
    tensors = {name: (tuple(t.shape), str(t.dtype), hashlib_tensor(t)) for name, t in state["parameters"].items()}
    history = state["history"]
    summary = {"optimizer_groups": groups, "aux_head_tensor_count": len(state["aux"]),
               "recorded_objective_terms": sorted(history[0]), "history_steps": len(history)}
    del state, moments, history
    return summary, tensors


def hashlib_tensor(tensor):
    h = hashlib.sha256()
    for block in tensor.detach().contiguous().view(-1).split(2**20):
        h.update(block.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main(profile, layer, result, check):
    assert_source_pin()
    if profile not in PROFILES or not 0 <= layer <= 15:
        raise ValueError("Invalid bounded diagnostic profile or layer")
    store, receipt, path = trained_context()
    tok = tokenizer_for(path)
    result.update(training=receipt["training"], reported_reload_exact=receipt["reload_exact"],
                  candidate_manifest=CANDIDATE, tokenizer_sha256=tok.sha256(), source_identity=SOURCE_ID,
                  recorded_validation_before=receipt["pre_ce"], recorded_router_before=receipt["router_before"])
    if profile == "snapshot":
        summary, historical = snapshot_report(store, check)
        gc.collect()
        model = load_model(path, CANDIDATE, tok, check)
        current = dict(model.named_parameters())
        differences = []
        for name, (shape, dtype, sha) in historical.items():
            check("snapshot_to_candidate")
            if name not in current or (tuple(current[name].shape), str(current[name].dtype),
                                       hashlib_tensor(current[name])) != (shape, dtype, sha):
                differences.append(name)
        result["snapshot"] = dict(summary, snapshot_parameters=len(historical), live_parameters=len(current),
                                  unmatched_tensors=differences,
                                  candidate_only_tensors=sorted(current.keys() - historical.keys()))
        return
    check("reconstruct_training_inputs")
    tasks, prior, replay, curriculum, prov = build_context(tok, receipt)
    if profile == "data":
        result["data_audit"] = data_report(tok, store, replay, curriculum, prov, check)
        return
    if profile == "gradients":
        gradient_report(tok, store, path, replay, curriculum, layer, result, check)
        return
    journal = original_eval_store(receipt)
    if profile == "cache":
        cache_report(tok, journal, tasks, prior, result, check)
        return
    fixed, fresh = selected_tasks(tasks, prior, fresh_panel(journal))
    parent_dir, parent_pin = PARENTS["v9b"]
    parent = load_model(VOLUME / parent_dir, parent_pin, tok, check)
    model = load_model(path, CANDIDATE, tok, check)
    restoration_report(model, parent, tok, fixed, fresh, prior, journal, tasks, profile, layer, result, check)


if __name__ == "__main__":
    dbutils.widgets.dropdown("profile", "cache", list(PROFILES))
    dbutils.widgets.text("layer", "0")
    profile = dbutils.widgets.get("profile")
    layer = int(dbutils.widgets.get("layer"))
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    budget = Budget(900)
    result = {"status": "DIAGNOSTICS_COMPLETE", "profile": profile, "layer": layer,
              "backend": "cpu", "optimizer_steps": 0, "quality_acceptance": False}
    try:
        main(profile, layer, result, lambda stage: budget.check(stage, reserve=30))
    except StagePaused as pause:
        result.update(status="DIAGNOSTICS_PAUSED", interrupted_stage=str(pause))
    dbutils.notebook.exit(json.dumps(result, allow_nan=False, sort_keys=True))
