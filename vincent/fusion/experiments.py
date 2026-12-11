"""Controlled small-scale CPU fusion experiments.

``run_cpu_experiments()`` trains two tiny source models on different capabilities
(dense side: digit-wise modular addition, character tokenizer; MoE side: string
reversal, two-digit-chunk tokenizer), then builds and jointly trains each fused
architecture and the unfused baselines, and writes
``docs/gptoss/results/fusion_cpu_experiments.json``.

Everything here is CPU-only with randomly initialised tiny models of a few hundred
thousand parameters. Numbers are feasibility evidence for the mechanisms; they are not,
and must not be reported as, full-scale or GPU results.
"""
from __future__ import annotations

import copy
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from vincent.fusion import compat
from vincent.fusion.adapters import FusionMember, get_adapter
from vincent.fusion.alignment import align_models
from vincent.fusion.checkpoint import load_fused, save_fused
from vincent.fusion.joint import (InterferenceMonitor, JointConfig, count_parameters, evaluate, fused_fn, joint_train,
                                  lm_fn, measure_flops)
from vincent.fusion.modules import BridgeSpec, FusedModel, FusionSpec, InterleaveSpec, TransplantSpec
from vincent.fusion.tasks import (char_tokenizer, chunk_tokenizer, make_tiny_gptoss, make_tiny_qwen3, pair_tokenizer,
                                  task_split, train_lm)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "docs" / "gptoss" / "results" / "fusion_cpu_experiments.json"
FUSION_LR = 1e-2   # new (fusion) parameters; source parameters use 1e-3
DISCLAIMER = ("Small-scale CPU prototype: tiny randomly initialised models (~0.2-0.6M parameters) trained for a few "
              "hundred steps on synthetic tasks. Not a full-scale result and not a GPU result.")


def _budget(quick: bool) -> Dict[str, int]:
    if quick:
        return dict(pre_dense=20, pre_moe=20, joint=6, n_test=40, n_probe=20, align_texts=40, eval_every=3,
                    merge_ft=4, conflict_every=2)
    return dict(pre_dense=450, pre_moe=300, joint=300, n_test=300, n_probe=100, align_texts=300, eval_every=50,
                merge_ft=60, conflict_every=10)


def pretrain_specialists(split, budget, seed: int = 0):
    ta, tb = char_tokenizer(), chunk_tokenizer()
    dense = make_tiny_qwen3(len(ta), seed=seed)
    moe = make_tiny_gptoss(len(tb), seed=seed + 1)
    t0 = time.time()
    dense.train()
    log_d = train_lm(lambda b: dense(b.ids).logits, dense.parameters(), ta, split["add"]["train"], budget["pre_dense"],
                     lr=1e-3, seed=seed)
    t1 = time.time()
    moe.train()
    log_m = train_lm(lambda b: moe(b.ids).logits, moe.parameters(), tb, split["rev"]["train"], budget["pre_moe"],
                     lr=3e-3, seed=seed)
    t2 = time.time()
    dense.eval()
    moe.eval()
    return (FusionMember("dense", dense, ta), FusionMember("moe", moe, tb),
            {"dense": {"task": "add", "steps": budget["pre_dense"], "lr": 1e-3, "seconds": round(t1 - t0, 1),
                       "loss_curve": log_d},
             "moe": {"task": "rev", "steps": budget["pre_moe"], "lr": 3e-3, "seconds": round(t2 - t1, 1),
                     "loss_curve": log_m}})


def eval_member(m: FusionMember, tests) -> Dict[str, Any]:
    fn = lm_fn(m.model, m.tokenizer)
    return {t: evaluate(fn, tests[t]) for t in sorted(tests)}


def weight_space_experiment(moe: FusionMember, split, budget, seed: int = 0) -> Dict[str, Any]:
    """Two fine-tunes of the same MoE model, one with experts re-indexed: naive vs aligned averaging."""
    tb = moe.tokenizer
    tests = {"rev": split["rev"]["test"][:budget["n_probe"]]}
    fts = []
    for k in range(2):
        m = copy.deepcopy(moe.model).train()
        train_lm(lambda b, m=m: m(b.ids).logits, m.parameters(), tb, split["rev"]["train"], budget["merge_ft"],
                 lr=3e-3, seed=seed + 10 + k)
        fts.append(m.eval())
    a, b = fts
    n = get_adapter(a).num_layers(a)
    sd_b_perm = compat.permute_moe_experts(b.state_dict(), n, torch.Generator().manual_seed(seed + 99))
    b_perm = copy.deepcopy(b)
    b_perm.load_state_dict(sd_b_perm)
    ma, mbp = FusionMember("ft_a", a, tb), FusionMember("ft_b_permuted", b_perm, tb)
    rep = compat.analyze_compatibility(ma, mbp, common_base=True)
    naive = compat.average_state_dicts(a.state_dict(), b_perm.state_dict(), rep)
    aligned, rep2, info = compat.merge_members(ma, mbp, align=True, common_base=True)
    true_perm_recovered = None
    res = {}
    for name, sd in [("naive_average", naive), ("aligned_average", aligned)]:
        m = copy.deepcopy(a)
        m.load_state_dict(sd)
        res[name] = eval_member(FusionMember(name, m.eval(), tb), tests)["rev"]
    with torch.no_grad():
        ids = torch.randint(0, len(tb), (4, 10))
        fp = float((b(ids).logits - b_perm(ids).logits).abs().max())
    base_sd = moe.model.state_dict()
    al_b, _ = compat.align_moe_experts(a.state_dict(), b_perm.state_dict(), n)
    ta_sd = compat.task_arithmetic(base_sd, [a.state_dict(), al_b], [rep, rep], [0.5, 0.5])
    m = copy.deepcopy(a)
    m.load_state_dict(ta_sd)
    res["task_arithmetic_aligned"] = eval_member(FusionMember("ta", m.eval(), tb), tests)["rev"]
    res["ft_a"] = eval_member(FusionMember("a", a, tb), tests)["rev"]
    res["ft_b_permuted"] = eval_member(FusionMember("b", b_perm, tb), tests)["rev"]
    return {"report_allows": {k: v.allowed for k, v in rep.methods.items()},
            "expert_reindex_function_max_abs_diff": fp,
            "expert_perms_found_layer0": info.get("expert_perms", [[]])[0],
            "rev_accuracy": res}


def refusal_record(dense: FusionMember, moe: FusionMember) -> Dict[str, Any]:
    rep = compat.analyze_compatibility(dense, moe)
    try:
        compat.average_state_dicts(dense.model.state_dict(), moe.model.state_dict(), rep)
        refused, msg = False, ""
    except compat.IncompatibleMergeError as e:
        refused, msg = True, str(e)
    return {"report": rep.to_dict(), "averaging_refused": refused, "refusal_message": msg[:600]}


def build_variants(matching: List[int], dense_layers: int) -> Dict[str, FusionSpec]:
    last = dense_layers - 1
    bridge_map = [(i, j) for i, j in enumerate(matching)]
    # The last receiver layer additionally reads the donor's top layer (its next-token state).
    if bridge_map[-1][1] != last:
        bridge_map.append((len(matching) - 1, last))
    return {
        "bridge_additive": FusionSpec("moe", bridges=[BridgeSpec(i, "dense", j) for i, j in bridge_map]),
        "bridge_xattn": FusionSpec("moe", bridges=[BridgeSpec(i, "dense", j, "xattn") for i, j in bridge_map]),
        "expert_transplant": FusionSpec("moe", transplants=[TransplantSpec(i, "dense", [j, last] if j != last else [j])
                                                            for i, j in enumerate(matching)]),
        "layer_interleave": FusionSpec("moe", interleaves=[InterleaveSpec(i, "dense", j) for i, j in enumerate(matching)]),
    }


def _param_matched_moe(target: int, vocab: int) -> torch.nn.Module:
    best = None
    for layers in range(2, 9):
        m = make_tiny_gptoss(vocab, layers=layers, seed=7)
        n = count_parameters(m)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (m, n)
    return best[0]


def run_cpu_experiments(out_path: Optional[str | Path] = DEFAULT_OUT, quick: bool = False, seed: int = 0,
                        variants: Optional[List[str]] = None) -> Dict[str, Any]:
    torch.manual_seed(seed)
    t_start = time.time()
    budget = _budget(quick)
    split = task_split(seed)
    tests = {t: split[t]["test"][:budget["n_test"]] for t in ("add", "rev")}
    probe = {t: split[t]["test"][:budget["n_probe"]] for t in ("add", "rev")}
    train = {t: split[t]["train"] for t in ("add", "rev")}

    dense, moe, pre_log = pretrain_specialists(split, budget, seed)
    result: Dict[str, Any] = {
        "disclaimer": DISCLAIMER,
        "environment": {"device": "cpu", "torch": torch.__version__, "threads": torch.get_num_threads(),
                        "python": platform.python_version(), "quick_mode": quick},
        "setup": {
            "tasks": {"add": "digit-wise (a_i + b_i) mod 10 of two 2-digit numbers, e.g. M47+38=75",
                      "rev": "reverse 4 letters from a-h, e.g. Rabcd|dcba"},
            "tokenizers": {"dense": "character-level (%d tokens)" % len(dense.tokenizer),
                           "moe": "characters + one token per 2-digit string (%d tokens)" % len(moe.tokenizer)},
            "models": {"dense": dense.describe(), "moe": moe.describe()},
            "parameters": {"dense": count_parameters(dense.model), "moe": count_parameters(moe.model)},
            "budget": budget, "seed": seed,
        },
        "pretraining": pre_log,
    }
    specialists = {"dense": eval_member(dense, tests), "moe": eval_member(moe, tests)}
    result["before_fusion"] = specialists

    # ---- compatibility analysis ----
    result["compatibility"] = {
        "tiny_dense_vs_moe": refusal_record(dense, moe),
        "full_scale": compat.analyze_full_scale(),
    }
    result["weight_space_same_arch"] = weight_space_experiment(moe, split, budget, seed)

    # ---- hidden-state alignment ----
    align_texts = train["add"][:budget["align_texts"] // 2] + train["rev"][:budget["align_texts"] // 2]
    t0 = time.time()
    al = align_models(moe, dense, align_texts, mlp_steps=0 if quick else 200)
    result["alignment"] = dict(al.to_dict(), seconds=round(time.time() - t0, 1),
                               note="rows: receiver (MoE) layers; cols: donor (dense) layers; block outputs; "
                                    "paired at shared character boundaries")

    # ---- fused variants + baselines ----
    specs = build_variants(al.matching, dense.num_layers)
    runs = [("bridge_additive", "none"), ("bridge_additive", "pcgrad"), ("bridge_additive", "freeze_sources"),
            ("bridge_additive", "gate_l2"), ("bridge_xattn", "none"), ("expert_transplant", "none"),
            ("layer_interleave", "none")]
    if variants is not None:
        runs = [r for r in runs if f"{r[0]}:{r[1]}" in variants or r[0] in variants]
    members = {"dense": dense, "moe": moe}
    flop_texts = tests["add"][:4] + tests["rev"][:4]
    recv_flops = measure_flops(moe.model, lambda: lm_fn(moe.model, moe.tokenizer)(flop_texts))
    donor_flops = measure_flops(dense.model, lambda: lm_fn(dense.model, dense.tokenizer)(flop_texts))
    monitor = InterferenceMonitor({"rev": specialists["moe"]["rev"]})
    fused_results: Dict[str, Any] = {}
    kept_for_ckpt = None
    for vname, mitig in runs:
        spec = specs[vname]
        fused = FusedModel(members, spec)
        init_used = fused.init_from_alignment(al)
        fn = fused_fn(fused)
        with torch.no_grad():
            inp = fused.encode(tests["rev"][:16] + tests["add"][:16])
            identical = bool(torch.equal(fused.eval()(inp), moe.model(inp.recv_ids).logits))
        at_init = {t: evaluate(fn, tests[t]) for t in tests}
        cfg = JointConfig(steps=budget["joint"], lr=1e-3, fusion_lr=FUSION_LR, mitigation=mitig,
                          gate_l2=0.05 if mitig == "gate_l2" else 0.0, conflict_every=budget["conflict_every"],
                          eval_every=budget["eval_every"], seed=seed)
        groups = fused.parameter_groups()
        gate_params = [p for n_, p in fused.named_parameters() if n_.endswith("gate")]
        fused.train()
        t0 = time.time()
        tr = joint_train(fn, groups, train, cfg, probe=probe, gates_fn=fused.gates, gate_params=gate_params,
                         aux_fn=fused.router_aux_loss)
        secs = time.time() - t0
        fused.eval()
        after = {t: evaluate(fn, tests[t]) for t in tests}
        donor_after = None
        if fused.donors:
            donor_after = evaluate(lm_fn(fused.donors["dense"], dense.tokenizer), tests["add"])
        n_total = count_parameters(fused)
        n_fusion = sum(p.numel() for p in groups["fusion"])
        flops = measure_flops(fused, lambda: fn(flop_texts))
        rev_curve = [e["rev"]["loss"] for e in tr["probe_curve"]]
        add_curve = [e["add"]["loss"] for e in tr["probe_curve"]]
        key = f"{vname}:{mitig}"
        fused_results[key] = {
            "spec": spec.to_dict(), "projection_init": init_used, "identical_to_receiver_at_init": identical,
            "at_init": at_init, "after_joint_training": after,
            "retention": {"moe_rev_accuracy_specialist": specialists["moe"]["rev"]["accuracy"],
                          "fused_rev_accuracy_after": after["rev"]["accuracy"],
                          "dense_add_accuracy_specialist": specialists["dense"]["add"]["accuracy"],
                          "fused_add_accuracy_after": after["add"]["accuracy"],
                          "donor_own_head_add_accuracy_after": donor_after["accuracy"] if donor_after else None},
            "interference": {"rev_probe_loss_curve": rev_curve, "add_probe_loss_curve": add_curve,
                             "rev_probe_loss_max_increase": round(max(rev_curve) - rev_curve[0], 4) if rev_curve else None,
                             "monitor_vs_moe_specialist": monitor.check({"rev": after["rev"]})},
            "training": {k: tr[k] for k in ("trainable_groups", "trainable_parameters", "summary")},
            "training_log": tr["log"], "gradient_cosines": tr["gradient_cosines"],
            "overhead": {"parameters_total": n_total, "parameters_fusion_new": n_fusion,
                         "parameters_vs_receiver": round(n_total / count_parameters(moe.model), 3),
                         "forward_flops_8_examples": flops, "receiver_forward_flops": recv_flops,
                         "donor_forward_flops": donor_flops, "flops_vs_receiver": round(flops / recv_flops, 3)},
            "final_gates": fused.gates(), "seconds": round(secs, 1),
        }
        if vname == "bridge_additive" and mitig == "none":
            kept_for_ckpt = fused
    result["fused"] = fused_results

    # ---- baselines ----
    base: Dict[str, Any] = {}
    for name, mem, lr in (("moe_alone_multitask_lr1e-3", moe, 1e-3), ("moe_alone_multitask_lr3e-3", moe, 3e-3),
                          ("dense_alone_multitask_lr1e-3", dense, 1e-3)):
        cfg = JointConfig(steps=budget["joint"], lr=lr, conflict_every=budget["conflict_every"],
                          eval_every=budget["eval_every"], seed=seed)
        m = copy.deepcopy(mem.model).train()
        fn = lm_fn(m, mem.tokenizer)
        tr = joint_train(fn, {"receiver": list(m.parameters())}, train, cfg, probe=probe)
        m.eval()
        base[name] = {"after_joint_training": {t: evaluate(fn, tests[t]) for t in tests},
                      "training": tr["summary"], "parameters": count_parameters(m),
                      "forward_flops_8_examples": measure_flops(m, lambda: fn(flop_texts))}
    target = (fused_results.get("bridge_additive:none") or next(iter(fused_results.values()), {})).get(
        "overhead", {}).get("parameters_total", 2 * count_parameters(moe.model))
    scratch = _param_matched_moe(target, len(moe.tokenizer)).train()
    fn = lm_fn(scratch, moe.tokenizer)
    total_steps = budget["pre_dense"] + budget["pre_moe"] + budget["joint"]
    tr = joint_train(fn, {"receiver": list(scratch.parameters())}, train,
                     JointConfig(steps=total_steps, lr=2e-3, conflict_every=budget["conflict_every"] * 5,
                                 eval_every=0, seed=seed))
    scratch.eval()
    base["param_matched_moe_scratch_multitask"] = {
        "after_joint_training": {t: evaluate(fn, tests[t]) for t in tests}, "training": tr["summary"],
        "parameters": count_parameters(scratch), "num_layers": scratch.config.num_hidden_layers, "steps": total_steps,
        "forward_flops_8_examples": measure_flops(scratch, lambda: fn(flop_texts))}
    base["ensemble_reference_oracle_routing"] = {
        "note": "reference only, not fusion: each task sent to its own specialist by its task tag",
        "after": {"add": specialists["dense"]["add"], "rev": specialists["moe"]["rev"]},
        "parameters": count_parameters(dense.model) + count_parameters(moe.model)}
    result["baselines"] = base

    # ---- adversarial gate drift ----
    if "bridge_additive" in specs:
        drift = FusedModel(members, specs["bridge_additive"]).eval()
        fn = fused_fn(drift)
        ok = {t: evaluate(fn, probe[t]) for t in ("rev",)}
        with torch.no_grad():
            for b in drift.bridges.values():
                b.gate.fill_(math.atanh(0.95))
        drifted = {t: evaluate(fn, probe[t]) for t in ("rev",)}
        result["adversarial_gate_drift"] = {
            "gates_zero": ok, "gates_drifted_to_0.95": drifted,
            "monitor_gates_zero": monitor.check(ok), "monitor_gates_drifted": monitor.check(drifted)}

    # ---- unified checkpoint round trip ----
    if kept_for_ckpt is not None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            man = save_fused(kept_for_ckpt, d)
            re = load_fused(d)
            sd1, sd2 = kept_for_ckpt.state_dict(), re.state_dict()
            inp = kept_for_ckpt.encode(tests["add"][:8])
            with torch.no_grad():
                same_logits = bool(torch.equal(kept_for_ckpt(inp), re(inp)))
            size = sum(p.stat().st_size for p in Path(d).iterdir())
        result["checkpoint_roundtrip"] = {
            "tensors": len(sd1), "bit_exact_state_dict": all(torch.equal(sd1[k], sd2[k]) for k in sd1),
            "bit_exact_logits": same_logits, "bytes_on_disk": size, "num_parameters": man["num_parameters"],
            "state_dict_sha256": man["state_dict_sha256"], "manifest_sha256": man["manifest_sha256"]}

    # ---- stress case: coarser receiver answer tokens ----
    result["granularity_stress"] = granularity_stress(dense, split, budget, tests, probe, train, seed)

    # ---- extensibility: third family through the same API ----
    result["extensibility"] = third_family_demo(moe)
    result["seconds_total"] = round(time.time() - t_start, 1)
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, default=_json_default))
    return result


@torch.no_grad()
def answer_digit_probe(dense: FusionMember, texts, n_fit: Optional[int] = None) -> Dict[str, Any]:
    """Linear-probe accuracy for each answer digit from the donor's state at '=' (per layer).
    Shows which answer information is causally available to a receiver at that position."""
    from vincent.fusion.alignment import collect_hidden_states, fit_linear
    hs, _ = collect_hidden_states(dense, texts)
    eq = texts[0].index("=")          # character tokenizer: token index == char index
    n_fit = n_fit or int(0.8 * len(texts))
    out = {}
    for layer, h in enumerate(hs):
        x = h[:, eq]
        accs = []
        for digit in (0, 1):
            y = torch.tensor([int(t[eq + 1 + digit]) for t in texts])
            w, b = fit_linear(x[:n_fit], torch.nn.functional.one_hot(y[:n_fit], 10).float(), 1e-2)
            accs.append(round(float(((x[n_fit:] @ w.T + b).argmax(-1) == y[n_fit:]).float().mean()), 3))
        out[f"layer_{layer}"] = {"first_answer_digit": accs[0], "second_answer_digit": accs[1]}
    return out


def granularity_stress(dense: FusionMember, split, budget, tests, probe, train, seed: int = 0) -> Dict[str, Any]:
    """Receiver whose tokenizer emits both answer digits as ONE token at '='. The donor (one
    digit per step) only has the first digit available causally there, so a bridge can
    supply at most part of the answer."""
    tok = pair_tokenizer()
    moe2 = make_tiny_gptoss(len(tok), seed=seed + 1).train()
    train_lm(lambda b: moe2(b.ids).logits, moe2.parameters(), tok, split["rev"]["train"], budget["pre_moe"], lr=3e-3,
             seed=seed)
    moe2.eval()
    recv = FusionMember("moe", moe2, tok)
    members = {"dense": dense, "moe": recv}
    last = dense.num_layers - 1
    spec = FusionSpec("moe", bridges=[BridgeSpec(i, "dense", last) for i in range(recv.num_layers)])
    fused = FusedModel(members, spec)
    fn = fused_fn(fused)
    fused.train()
    tr = joint_train(fn, fused.parameter_groups(), train,
                     JointConfig(steps=budget["joint"], lr=1e-3, fusion_lr=FUSION_LR, conflict_every=0, eval_every=0,
                                 seed=seed), gates_fn=fused.gates)
    fused.eval()
    m = copy.deepcopy(moe2).train()
    fn_b = lm_fn(m, tok)
    joint_train(fn_b, {"receiver": list(m.parameters())}, train,
                JointConfig(steps=budget["joint"], lr=3e-3, conflict_every=0, eval_every=0, seed=seed))
    m.eval()
    n_probe = min(len(train["add"]), 1500 if budget["joint"] > 50 else 100)
    return {"receiver_tokenizer": "one token per 2-digit string (answer = 1 token)",
            "bridge_additive_after": {t: evaluate(fn, tests[t]) for t in tests},
            "receiver_alone_after": {t: evaluate(fn_b, tests[t]) for t in tests},
            "nonfinite_steps": tr["summary"]["nonfinite_steps"], "final_gates": fused.gates(),
            "donor_answer_digit_probe_at_equals": answer_digit_probe(dense, train["add"][:n_probe])}


def third_family_demo(moe: FusionMember) -> Dict[str, Any]:
    """Fuse a tiny Llama-family model into the MoE receiver through the generic API."""
    import transformers
    from vincent.fusion.tokenization import VocabTokenizer
    from vincent.fusion.tasks import BASE_CHARS
    torch.manual_seed(3)
    tok = VocabTokenizer(BASE_CHARS + ["ab", "cd", "ef", "gh"])
    llama = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=len(tok), hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, attn_implementation="eager")).eval()
    third = FusionMember("third", llama, tok)
    rep = compat.analyze_compatibility(third, moe)
    spec = FusionSpec("moe", bridges=[BridgeSpec(1, "third", 2)], transplants=[TransplantSpec(0, "third", [1])],
                      interleaves=[InterleaveSpec(0, "third", 0)])
    fused = FusedModel({"third": third, "moe": moe}, spec).eval()
    texts = ["Rabcd|dcba", "M12+34=46", "Rhgfe|efgh"]
    with torch.no_grad():
        inp = fused.encode(texts)
        same = bool(torch.equal(fused(inp), moe.model(inp.recv_ids).logits))
    return {"family": third.adapter.family, "adapter": type(third.adapter).__name__,
            "averaging_allowed": rep.allowed("weight_averaging"),
            "bridge_transplant_interleave_identical_at_init": same,
            "parameters_fused": count_parameters(fused)}


def _json_default(o):
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


if __name__ == "__main__":  # pragma: no cover
    import sys
    r = run_cpu_experiments(quick="--quick" in sys.argv)
    print(json.dumps({k: r[k] for k in ("before_fusion", "seconds_total")}, indent=1))
