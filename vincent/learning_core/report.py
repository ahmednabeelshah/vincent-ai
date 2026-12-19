"""Build the decision ledger and result tables from run directories. Pure post-processing of saved results.

    python -m vincent.learning_core.report <runs_root> <out_dir>

Every acceptance or rejection below comes from `cycle.decide` applied to paired seeds. Nothing is edited by hand.
"""
from __future__ import annotations

import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

from .cycle import Ledger, config_hash, decide


def load_group(d: Path, prefix: str) -> dict:
    groups = collections.defaultdict(dict)
    for f in sorted(d.glob(f"{prefix}*.json")):
        if f.name.endswith(".cfg.json"):
            continue
        m = re.match(r"(.+)_s(\d+)\.json$", f.name)
        if m:
            groups[m.group(1)][int(m.group(2))] = json.loads(f.read_text())
    return groups


def paired(a: dict, b: dict):
    seeds = sorted(set(a) & set(b))
    return [a[s] for s in seeds], [b[s] for s in seeds], seeds


def phased_view(res: dict) -> dict:
    """Adapt a phased result to the plain schema: mean exact match over all family groups after the last phase."""
    last = res["phase_results"][-1]["tests"]
    ems = {k: v["em"] for k, v in last.items()}
    first_after_own = {str(i): pr["tests"][str(i)]["em"] for i, pr in enumerate(res["phase_results"])}
    forgetting = {k: first_after_own[k] - ems[k] for k in ems}
    return {"test": {"em": st.fmean(ems.values())}, "ret": st.fmean(v for k, v in ems.items() if k != str(len(ems) - 1)) if len(ems) > 1 else ems["0"],
            "final_em": ems, "em_when_learned": first_after_own, "forgetting": forgetting,
            "mean_forgetting": st.fmean(forgetting.values())}


def summarize(res: dict) -> dict:
    keys = ("dev", "test", "ood_len5")
    return {k: res[k]["em"] for k in keys if k in res} | {"token_acc": res["dev_tf"]["response_token_acc"], "tf_ce": res["dev_tf"]["response_ce"]}


def main(root: str, out: str) -> None:
    root_p, out_p = Path(root), Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    led_path = out_p / "ledger.jsonl"
    if led_path.exists():
        led_path.unlink()
    ledger = Ledger(led_path)
    summary = {"arms": {}, "decisions": []}

    def add(name, group):
        summary["arms"][name] = {str(s): summarize(r) for s, r in group.items()}

    e6 = load_group(root_p / "e6", "e6_")
    e1 = load_group(root_p / "e1", "e1_")
    e2 = load_group(root_p / "e2", "e2_")
    for n, g in {**e1, **e2}.items():
        add(n, g)

    def hyp(name, cand, base, rationale, mutation, control=None, **kw):
        """`control` (optional) is a compute-matched baseline; a gain that does not survive it is rejected."""
        b, c, seeds = paired(base, cand)
        if not seeds:
            return
        v = decide(b, c, **kw)
        v["seeds"] = seeds
        if control is not None:
            cb, cc, _ = paired(control, cand)
            cv = decide(cb, cc, **kw)
            v["compute_matched"] = {"mean_delta": cv["mean_delta"], "paired_deltas": cv["paired_deltas"], "decision": cv["decision"]}
            if cv["decision"] == "rejected" and v["decision"] == "accepted":
                v["decision"] = "rejected"
                v["reasons"] = v["reasons"] + [f"does not survive the compute-matched control (mean delta {cv['mean_delta']:+.4f})"]
        summary["decisions"].append({"hypothesis": name, **{k: v[k] for k in ("decision", "mean_delta", "paired_deltas", "baseline_mean", "candidate_mean", "reasons", "seeds")}, **({"compute_matched": v["compute_matched"]} if "compute_matched" in v else {})})
        ledger.append({"hypothesis": name, "rationale": rationale, "mutation": mutation, "config_hash": config_hash({"h": name, **mutation}),
                       "evidence": v, "decision": v["decision"]})

    if "e1_digit_direct" in e1:
        hyp("digit_atomic_encoding_vs_bpe", e1["e1_digit_direct"], e1["e1_bpe_direct"],
            "BPE chunks digits inconsistently (place value misaligned in 51% of 4-digit pairs); one token per digit removes that.",
            {"enc": "digit", "resp": "direct"})
    if "e1_digit_reversed" in e1:
        hyp("reversed_answer_vs_direct", e1["e1_digit_reversed"], e1["e1_digit_direct"],
            "Least-significant-digit-first output lets carries propagate causally.", {"resp": "reversed"})
    if "e1_digit_scratch" in e1:
        hyp("verified_scratchpad_vs_direct", e1["e1_digit_scratch"], e1["e1_digit_direct"],
            "Column-step supervision turns one hard map into many local verified maps.", {"resp": "scratch"})
        hyp("digit_scratch_vs_native_bpe_direct", e1["e1_digit_scratch"], e1["e1_bpe_direct"],
            "Combined intervention against the native baseline format.", {"enc": "digit", "resp": "scratch"})
        base = e1["e1_digit_scratch"]
        for name, key, why, mut in [("place_value_embedding", "e2_pv", "Right-aligned digit index gives attention an explicit place-value coordinate.", {"pv": True}),
                                    ("looped_depth_2", "e2_loop2", "Weight-tied second pass adds iterative depth without parameters.", {"loops": 2}),
                                    ("place_value_plus_loop2", "e2_pv_loop2", "Both mechanisms together.", {"pv": True, "loops": 2}),
                                    ("staged_curriculum", "e2_staged", "Unlock digit length progressively with replay of lower levels.", {"curriculum": "staged"})]:
            if key in e2:
                ctrl = e6.get("e6_base_matched") if "loop" in key else None
                hyp(name, e2[key], base, why, mut, control=ctrl)

    e8 = load_group(root_p / "e8", "e8_")
    for n, g in e8.items():
        add(n, g)
    if "e8_scratch2" in e8 and "e1_digit_scratch" in e1:
        hyp("extended_verified_scratchpad_all_arithmetic_families", e8["e8_scratch2"], e1["e1_digit_scratch"],
            "Extend verified steps from add/sub/mul-partials to long division, running sums, net profit, funding, margin, position size and drawdown.",
            {"resp": "scratch2", "max_len": 140, "max_seq_len": 160}, control=e6.get("e6_base_matched"))
    for n, g in e6.items():
        add(n, g)
    if "e6_base_matched" in e6 and "e2_loop2" in e2:
        hyp("looped_depth_2_vs_compute_matched_base", e2["e2_loop2"], e6["e6_base_matched"],
            "Looped depth costs about 1.9x training time; the control trains the unlooped model for 1.9x the steps.", {"loops": 2, "control": "steps x1.9"})
    if "e6_base_matched" in e6 and "e1_digit_scratch" in e1:
        hyp("training_budget_5700_vs_3000_steps", e6["e6_base_matched"], e1["e1_digit_scratch"],
            "Is the 3000-step baseline under-trained? Same config, 1.9x the updates.", {"steps": 5700})
    e4 = load_group(root_p / "e4", "e4_")
    e4v = {n: {s: phased_view(r) for s, r in g.items()} for n, g in e4.items()}
    for n, g in e4v.items():
        summary["arms"][n] = {str(s): {k: v for k, v in r.items()} for s, r in g.items()}
    if "e4_naive" in e4v:
        for n, why in (("e4_replay", "Replay of earlier verified tasks while learning new families."),
                       ("e4_replay_anchor", "Replay plus Fisher-weighted anchor to earlier parameters.")):
            if n in e4v:
                hyp(f"retention_{n[3:]}_vs_naive", e4v[n], e4v["e4_naive"], why, {"retention": n}, metric="test", min_gain=0.02, retention_key="ret")
    if "e4_replay" in e4v and "e4_replay_anchor" in e4v:
        hyp("fisher_anchor_on_top_of_replay", e4v["e4_replay_anchor"], e4v["e4_replay"],
            "Does the Fisher-weighted anchor add anything once replay is present?", {"anchor": 2.0, "replay": 0.3}, metric="test", min_gain=0.02, retention_key="ret")
    e5 = load_group(root_p / "e5", "e5_")
    e5v = {n: {s: phased_view(r) for s, r in g.items()} for n, g in e5.items()}
    for n, g in e5v.items():
        summary["arms"][n] = {str(s): {k: v for k, v in r.items()} for s, r in g.items()}
    if "e5_plain" in e5v and "e5_selfcorrect" in e5v:
        hyp("failure_mining_self_correction_vs_plain", e5v["e5_selfcorrect"], e5v["e5_plain"],
            "Re-mine the model's own failures with the programmatic verifier and oversample failing cells and items.", {"adaptive": True})
    e7 = load_group(root_p / "e7", "e7_")
    for n, g in e7.items():
        e7v = {s_: phased_view(r) for s_, r in g.items()}
        summary["arms"][n] = {str(s_): v for s_, v in e7v.items()}
        if "e5_plain" in e5v:
            hyp("failure_mining_mild_vs_plain", e7v, e5v["e5_plain"],
                "Same mechanism with 10% failed-item replay and no cell reweighting, to test whether repetition caused the loss.", {"adaptive": True, "fail_frac": 0.10, "cell_weight": False})
    (out_p / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    for d in summary["decisions"]:
        print(f"{d['decision']:9s} {d['hypothesis']:42s} mean_delta={d['mean_delta']:+.4f} deltas={[round(x,3) for x in d['paired_deltas']]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
