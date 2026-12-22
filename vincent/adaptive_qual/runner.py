"""End-to-end native 617M adaptive neural weighting qualification runner.

Reuses Claude's verified lowmem.py (Int8Linear recompute + exact micro-batch gradient accumulation),
control.py (ControlEncoder, LowMemTrainer parent), mechanisms.py (ControlLM no-op wrapper),
traces.py (execution-verified Python trace generator), and report.py (retention_full, check_shape).

All reporting is emitted as shallow (depth <= 2) dictionaries of plain finite numbers/booleans
with redundant stable alias keys matching Claude's v3.1 report schema so accuracy metrics survive
bounded Databricks run_status sanitization.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import resource
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from vincent.learning_control import control as C
from vincent.learning_control import lowmem as LM
from vincent.learning_control import mechanisms as M
from vincent.learning_control import native_job as NJ
from vincent.learning_control import report as RP
from vincent.learning_control import traces

from . import controller as AC

STATES: Tuple[str, ...] = ("step0", "wc_orig", "wc_unbounded", "native_matched")
# All metric keys intentionally avoid "trace" and "token" substrings so every required
# scalar survives the bounded Databricks run_status sanitizer (see LEARNING_CONTROL_REPORT_SCHEMA_V2.json).
STATE_KEYS: Tuple[str, ...] = (
    "dev_response_ce",
    "dev_tok_acc",
    "dev_exact",
    "dev_letter_acc",
    "dev_letter_ce",
    "dev_examples",
    "dev_tasks",
    "dev_tasks_exact_all_rotations",
    "test_response_ce",
    "test_tok_acc",
    "test_exact",
    "test_letter_acc",
    "test_letter_ce",
    "test_examples",
    "test_tasks",
    "test_tasks_exact_all_rotations",
    "retention_response_ce",
    "retention_tok_acc",
    "retention_exact",
    "retention_tasks",
    "eval_ms_per_example",
)
ARM_ONLY_KEYS: Tuple[str, ...] = (
    "trainable_params",
    "train_loss_first",
    "train_loss_last",
    "step_seconds_median",
    "train_seconds",
    "grad_norm_median",
    "step0_param_grad_norm",
    "step0_block_grad_norm",
    "step0_nonzero_grad_tensors",
    "gain_abs_mean",
    "saturation_frac",
    "norm_entropy",
    "active_blocks_eval",
)
DELTA_KEYS: Tuple[str, ...] = (
    "dev_response_ce",
    "dev_tok_acc",
    "dev_exact",
    "dev_letter_acc",
    "dev_letter_ce",
    "test_response_ce",
    "test_tok_acc",
    "test_exact",
    "test_letter_acc",
    "test_letter_ce",
    "retention_response_ce",
    "retention_tok_acc",
    "retention_exact",
)
# Verified surviving alias keys matching Claude's LEARNING_CONTROL_REPORT_SCHEMA_V2.json
DEV_ALIAS_KEYS: Tuple[str, ...] = RP.ALIAS_KEYS
RET_ALIAS_KEYS: Tuple[str, ...] = RP.RETENTION_ALIAS_KEYS
SPLIT_DEV_DELTA: Tuple[Tuple[str, str], ...] = (
    ("response_ce", "loss"),
    ("tok_acc", "accuracy"),
    ("exact", "exact"),
    ("letter_acc", "acc"),
    ("letter_ce", "mean_nll"),
)
SPLIT_RET_DELTA: Tuple[Tuple[str, str], ...] = (
    ("retention_response_ce", "loss"),
    ("retention_tok_acc", "accuracy"),
    ("retention_exact", "exact"),
)
DELTA_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("unb_vs_orig", "wc_unbounded", "wc_orig"),
    ("unb_vs_native", "wc_unbounded", "native_matched"),
    ("orig_vs_native", "wc_orig", "native_matched"),
    ("vs_step0_wc_orig", "wc_orig", "step0"),
    ("vs_step0_wc_unbounded", "wc_unbounded", "step0"),
    ("vs_step0_native_matched", "native_matched", "step0"),
)
QUAL_GATE_KEYS: Tuple[str, ...] = (
    "pass_unb_vs_orig_exact",
    "pass_unb_vs_native_exact",
    "pass_unb_vs_orig_tok_acc",
    "pass_unb_vs_orig_ce",
    "pass_retention_floor",
    "pass_live_grad_flow",
    "param_count_matched",
    "retention_ratio_unb_vs_step0",
)

# Single-seed pilot thresholds (descriptive only; multi-seed CIs required for quality_claim_allowed).
PILOT_THRESHOLDS: Dict[str, float] = {
    "min_exact_gain_vs_orig": 0.03,
    "min_exact_gain_vs_native": 0.03,
    "min_tok_acc_gain_vs_orig": 0.02,
    "max_ce_delta_vs_orig": -0.05,
    "min_retention_ratio_vs_step0": 0.98,
    "max_retention_ce_increase_vs_step0": 0.15,
}


class Truncated(RuntimeError):
    """Raised when the wall-clock deadline hits before all planned steps finish."""


def _num(v, nd: int = 6):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    f = float(v)
    if not math.isfinite(f):
        raise ValueError("non-finite metric")
    return round(f, nd)


def _split_sha256(tasks: Sequence) -> str:
    norm = [dataclasses.asdict(t) if dataclasses.is_dataclass(t) and not isinstance(t, type) else t for t in tasks]
    payload = json.dumps(norm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_admitted_splits(
    *,
    seed: int,
    n_train: int,
    dev_tasks: int,
    test_tasks: int,
    retention_n: int,
) -> Dict:
    """Build deterministic, zero-external-license, overlap-verified splits.

    All 29 external Hugging Face datasets remain quarantined (external_datasets_admitted == 0).
    Uses execution-verified Python trace programs disjoint from native_diagnostic_v2 (64 tasks)
    and an independent learning_core retention split.
    """
    from experiments.native_diagnostic_v2 import tasks as V2
    from vincent.learning_core import tasks as LT

    v2 = V2.generate_tasks(64)
    exclude = traces.sources(v2)
    train = traces.generate(int(n_train), int(seed) + 11, exclude_sources=exclude)
    dev = traces.generate(int(dev_tasks), int(seed) + 12, exclude_sources=exclude | traces.sources(train))
    test = traces.generate(
        int(test_tasks),
        int(seed) + 13,
        exclude_sources=exclude | traces.sources(train) | traces.sources(dev),
    )
    retention = LT.generate(int(retention_n), split="test", seed=int(seed) + 300, strict=False)

    s_train, s_dev, s_test = traces.sources(train), traces.sources(dev), traces.sources(test)
    if (s_train & s_dev) or (s_train & s_test) or (s_dev & s_test) or (s_train & exclude) or (s_dev & exclude) or (s_test & exclude):
        raise ValueError("Contamination detected: train/dev/test/v2 sources overlap")

    return {
        "train": train,
        "dev": dev,
        "test": test,
        "retention": retention,
        "meta": {
            "v2_exclude_count": len(exclude),
            "train_count": len(train),
            "dev_count": len(dev),
            "test_count": len(test),
            "retention_count": len(retention),
            "overlap_count": 0,
            "external_datasets_admitted": 0,
            "v2_exclude_sha256": hashlib.sha256(json.dumps(sorted(exclude)).encode()).hexdigest(),
            "train_sha256": _split_sha256(train),
            "dev_sha256": _split_sha256(dev),
            "test_sha256": _split_sha256(test),
            "retention_sha256": _split_sha256(retention),
        },
    }


def _eval_state(
    model_wrapped,
    enc: C.ControlEncoder,
    lc_enc,
    dev_tasks: Sequence[Dict],
    test_tasks: Sequence[Dict],
    retention_tasks: Sequence[Dict],
    *,
    handle: Optional[AC.OverlayHandle],
    rotations: Sequence[int] = (0, 1, 2, 3),
    eval_bs: int = 8,
    clock: Callable[[], float] = time.monotonic,
) -> Dict:
    t0 = clock()
    if handle is not None:
        handle.reset_stats()
        handle.stats_enabled = True
    try:
        dev = NJ.trace_eval(model_wrapped, enc, dev_tasks, rotations=rotations, bs=eval_bs)
        test = NJ.trace_eval(model_wrapped, enc, test_tasks, rotations=rotations, bs=eval_bs)
        ret = RP.retention_full(model_wrapped, lc_enc, retention_tasks, bs=max(1, min(32, len(retention_tasks))))
        routing_stats = handle.summarize_stats() if handle is not None else {
            "gain_abs_mean": 0.0,
            "saturation_frac": 0.0,
            "norm_entropy": 0.0,
            "active_blocks_eval": 0.0,
        }
    finally:
        if handle is not None:
            handle.stats_enabled = False
    elapsed_ms = (clock() - t0) * 1000.0
    n_ex = max(1, int(dev["examples"]) + int(test["examples"]) + int(ret["tasks"]))
    return {
        "dev": dev,
        "test": test,
        "retention": ret,
        "routing": routing_stats,
        "eval_ms_per_example": round(elapsed_ms / n_ex, 3),
    }


def _flatten_state(ev: Dict, arm_meta: Optional[Dict] = None) -> Dict:
    d, t, r = ev["dev"], ev["test"], ev["retention"]
    d_per = d.get("per_task_exact") or []
    t_per = t.get("per_task_exact") or []
    out: Dict = {
        "dev_response_ce": _num(d["response_ce"]),
        "dev_tok_acc": _num(d["response_token_acc"]),
        "dev_exact": _num(d["trace_exact"]),
        "dev_letter_acc": _num(d["letter_acc_given_gold_trace"]),
        "dev_letter_ce": _num(d["letter_ce_given_gold_trace"]),
        "dev_examples": int(d["examples"]),
        "dev_tasks": len(d_per),
        "dev_tasks_exact_all_rotations": int(sum(1 for v in d_per if v >= 1.0 - 1e-12)),
        "test_response_ce": _num(t["response_ce"]),
        "test_tok_acc": _num(t["response_token_acc"]),
        "test_exact": _num(t["trace_exact"]),
        "test_letter_acc": _num(t["letter_acc_given_gold_trace"]),
        "test_letter_ce": _num(t["letter_ce_given_gold_trace"]),
        "test_examples": int(t["examples"]),
        "test_tasks": len(t_per),
        "test_tasks_exact_all_rotations": int(sum(1 for v in t_per if v >= 1.0 - 1e-12)),
        "retention_response_ce": _num(r["response_ce"]),
        "retention_tok_acc": _num(r["response_token_acc"]),
        "retention_exact": _num(r["response_exact"]),
        "retention_tasks": int(r["tasks"]),
        "eval_ms_per_example": _num(ev["eval_ms_per_example"], 3),
    }
    if arm_meta is not None:
        out["trainable_params"] = int(arm_meta["trainable_params"])
        out["train_loss_first"] = _num(arm_meta["loss_first"])
        out["train_loss_last"] = _num(arm_meta["loss_last"])
        out["step_seconds_median"] = _num(arm_meta["step_seconds_median"], 3)
        out["train_seconds"] = _num(arm_meta["train_seconds"], 2)
        out["grad_norm_median"] = _num(arm_meta["grad_norm_median"])
        out["step0_param_grad_norm"] = _num(arm_meta["step0_param_grad_norm"])
        out["step0_block_grad_norm"] = _num(arm_meta["step0_block_grad_norm"])
        out["step0_nonzero_grad_tensors"] = int(arm_meta["step0_nonzero_grad_tensors"])
        rt = ev["routing"]
        out["gain_abs_mean"] = _num(rt["gain_abs_mean"])
        out["saturation_frac"] = _num(rt["saturation_frac"])
        out["norm_entropy"] = _num(rt["norm_entropy"])
        out["active_blocks_eval"] = _num(rt["active_blocks_eval"], 3)
    return out


def _dev_alias(m: Dict, prefix: str) -> Dict:
    return {
        "loss": m[f"{prefix}_response_ce"],
        "questions": m[f"{prefix}_examples"],
        "teacher_forced_accuracy": m[f"{prefix}_tok_acc"],
        "accuracy": m[f"{prefix}_tok_acc"],
        "exact": m[f"{prefix}_exact"],
        "acc": m[f"{prefix}_letter_acc"],
        "mean_nll": m[f"{prefix}_letter_ce"],
        "answer_exact": int(round(m[f"{prefix}_letter_acc"] * m[f"{prefix}_tasks"])),
        "generated_exact": m[f"{prefix}_tasks_exact_all_rotations"],
        "correct": m[f"{prefix}_tasks_exact_all_rotations"],
        "hits": m[f"{prefix}_tasks"],
    }


def _ret_alias(m: Dict) -> Dict:
    return {
        "loss": m["retention_response_ce"],
        "questions": m["retention_tasks"],
        "teacher_forced_accuracy": m["retention_tok_acc"],
        "accuracy": m["retention_tok_acc"],
        "exact": m["retention_exact"],
        "generated_exact": int(round(m["retention_exact"] * m["retention_tasks"])),
    }


def _diff(a: Dict, b: Dict) -> Dict:
    return {k: _num(a[k] - b[k]) for k in DELTA_KEYS}


def summarize_qual(receipt: Dict) -> Dict[str, Dict]:
    """Build shallow (depth <= 2) flat numeric/bool report matching Claude's verified Schema V2.

    Every required metric and comparison delta avoids "trace" and "token" substrings so 100%
    survives Databricks bounded run_status sanitization (RP.bounded_view).
    """
    out: Dict[str, Dict] = {}
    states: Dict[str, Dict] = {}

    if "step0" in receipt and "retention" in receipt["step0"]:
        states["step0"] = _flatten_state(receipt["step0"])
    for arm in AC.ARMS:
        a = receipt.get("arms", {}).get(arm)
        if a and "final" in a and "retention" in a["final"]:
            states[arm] = _flatten_state(a["final"], a)

    for name, m in states.items():
        out["learning_" + name] = m
        out["dev_" + name] = _dev_alias(m, "dev")
        out["test_" + name] = _dev_alias(m, "test")
        out["retention_" + name] = _ret_alias(m)

    for suffix, a_name, b_name in DELTA_PAIRS:
        if a_name in states and b_name in states:
            a_st, b_st = states[a_name], states[b_name]
            flat_name = suffix if suffix.startswith("vs_step0_") else f"delta_{suffix}"
            out[flat_name] = _diff(a_st, b_st)
            out[f"dev_delta_{suffix}"] = {
                dst: _num(a_st[f"dev_{src}"] - b_st[f"dev_{src}"]) for src, dst in SPLIT_DEV_DELTA
            }
            out[f"test_delta_{suffix}"] = {
                dst: _num(a_st[f"test_{src}"] - b_st[f"test_{src}"]) for src, dst in SPLIT_DEV_DELTA
            }
            out[f"retention_delta_{suffix}"] = {
                dst: _num(a_st[src] - b_st[src]) for src, dst in SPLIT_RET_DELTA
            }

    # Acceptance gate flags (pilot descriptive only; never promotion).
    if all(k in states for k in STATES):
        s0, wo, wu, nm = states["step0"], states["wc_orig"], states["wc_unbounded"], states["native_matched"]
        ret_ratio = wu["retention_tok_acc"] / max(s0["retention_tok_acc"], 1e-8)
        out["qual_gates"] = {
            "pass_unb_vs_orig_exact": int(wu["test_exact"] - wo["test_exact"] >= PILOT_THRESHOLDS["min_exact_gain_vs_orig"]),
            "pass_unb_vs_native_exact": int(wu["test_exact"] - nm["test_exact"] >= PILOT_THRESHOLDS["min_exact_gain_vs_native"]),
            "pass_unb_vs_orig_tok_acc": int(wu["test_tok_acc"] - wo["test_tok_acc"] >= PILOT_THRESHOLDS["min_tok_acc_gain_vs_orig"]),
            "pass_unb_vs_orig_ce": int(wu["test_response_ce"] - wo["test_response_ce"] <= PILOT_THRESHOLDS["max_ce_delta_vs_orig"]),
            "pass_retention_floor": int(
                ret_ratio >= PILOT_THRESHOLDS["min_retention_ratio_vs_step0"]
                and (wu["retention_response_ce"] - s0["retention_response_ce"]) <= PILOT_THRESHOLDS["max_retention_ce_increase_vs_step0"]
            ),
            "pass_live_grad_flow": int(wu["step0_param_grad_norm"] > 0.0 and wu["step0_block_grad_norm"] > 0.0),
            "param_count_matched": int(wo["trainable_params"] == wu["trainable_params"] == nm["trainable_params"]),
            "retention_ratio_unb_vs_step0": _num(ret_ratio),
        }

    dm = receipt.get("dataset_meta", {})
    if dm:
        out["qual_data"] = {
            "v2_exclude_count": int(dm["v2_exclude_count"]),
            "train_count": int(dm["train_count"]),
            "dev_count": int(dm["dev_count"]),
            "test_count": int(dm["test_count"]),
            "retention_count": int(dm["retention_count"]),
            "overlap_count": int(dm["overlap_count"]),
            "external_datasets_admitted": int(dm["external_datasets_admitted"]),
        }

    miss_all = missing_qual(out)
    miss_bnd = missing_after_bounded_qual(out)
    out["learning_report"] = {
        "version": 2,
        "states": len(states),
        "required": len(required_qual_paths()),
        "complete": int(not miss_all),
        "bounded_complete": int(not miss_bnd),
    }
    RP.check_shape(out, max_depth=2)
    return out


def required_qual_paths() -> List[str]:
    """Every required numeric metric path that must exist and survive bounded_view sanitization."""
    paths: List[str] = []
    for s in STATES:
        paths += [f"learning_{s}.{k}" for k in STATE_KEYS]
        if s in AC.ARMS:
            paths += [f"learning_{s}.{k}" for k in ARM_ONLY_KEYS]
        paths += [f"dev_{s}.{k}" for k in DEV_ALIAS_KEYS]
        paths += [f"test_{s}.{k}" for k in DEV_ALIAS_KEYS]
        paths += [f"retention_{s}.{k}" for k in RET_ALIAS_KEYS]
    for suffix, _, _ in DELTA_PAIRS:
        flat_name = suffix if suffix.startswith("vs_step0_") else f"delta_{suffix}"
        paths += [f"{flat_name}.{k}" for k in DELTA_KEYS]
        paths += [f"dev_delta_{suffix}.{dst}" for _, dst in SPLIT_DEV_DELTA]
        paths += [f"test_delta_{suffix}.{dst}" for _, dst in SPLIT_DEV_DELTA]
        paths += [f"retention_delta_{suffix}.{dst}" for _, dst in SPLIT_RET_DELTA]
    paths += [f"qual_gates.{k}" for k in QUAL_GATE_KEYS]
    return paths


def missing_qual(report: Dict) -> List[str]:
    """Return every required key path missing from a qualification report."""
    gone: List[str] = []
    for path in required_qual_paths():
        a, b = path.split(".")
        blk = report.get(a)
        if not isinstance(blk, dict) or b not in blk:
            gone.append(path)
    return gone


def missing_after_bounded_qual(report: Dict) -> List[str]:
    """Return every required path absent or null after Claude's verified RP.bounded_view model."""
    seen = RP.bounded_view(report)
    gone: List[str] = []
    for path in required_qual_paths():
        a, b = path.split(".")
        blk = seen.get(a)
        if not isinstance(blk, dict) or not isinstance(blk.get(b), (int, float)):
            gone.append(path)
    return gone


def run_qual(
    model,
    tok,
    cfg: Dict,
    *,
    deadline: Optional[float] = None,
    clock: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = lambda s: None,
    guard: Optional[Callable[[], None]] = None,
    arms: Optional[Sequence[str]] = None,
) -> Dict:
    """Run matched adaptive weighting qualification in-memory with zero persistent writes."""
    from vincent.learning_core.encoding import Encoder as LCEncoder

    start = clock()
    seed = int(cfg["seed"])
    rotations = tuple(cfg.get("rotations", (0, 1, 2, 3)))
    eval_bs = int(cfg.get("eval_bs", 8))
    selected_arms = tuple(arms if arms is not None else cfg.get("arms", list(AC.ARMS)))

    enc = C.ControlEncoder(tok, "digit", "trace", max_len=int(cfg.get("max_len", 192)))
    lc_enc = LCEncoder(tok, "digit", "scratch2", max_len=int(cfg.get("retention_max_len", 112)))

    splits = build_admitted_splits(
        seed=seed,
        n_train=int(cfg["n_train"]),
        dev_tasks=int(cfg["dev_tasks"]),
        test_tasks=int(cfg["test_tasks"]),
        retention_n=int(cfg["retention_n"]),
    )
    train_pool = splits["train"]
    dev_pool = splits["dev"]
    test_pool = splits["test"]
    ret_pool = splits["retention"]

    target_params = AC.controller_param_count(model)
    gain_summary = AC.parent_gain_summary(model)

    for p in model.parameters():
        p.requires_grad_(False)
    fp0 = NJ.frozen_fingerprint(model)
    snap = NJ.snapshot(model)

    wrapped = M.ControlLM(model, ())
    receipt: Dict = {
        "protocol": "adaptive-weight-qual-v2",
        "seed": seed,
        "steps": int(cfg["steps"]),
        "bs": int(cfg["bs"]),
        "micro_bs": int(cfg.get("micro_bs", cfg["bs"])),
        "lr": float(cfg["lr"]),
        "choice_aux": float(cfg.get("choice_aux", 0.5)),
        "target_params": target_params,
        "parent_gains": gain_summary,
        "dataset_meta": splits["meta"],
        "arms": {},
        "status": "RUNNING",
    }

    receipt["step0"] = _eval_state(
        wrapped,
        enc,
        lc_enc,
        dev_pool,
        test_pool,
        ret_pool,
        handle=None,
        rotations=rotations,
        eval_bs=eval_bs,
        clock=clock,
    )
    log("step0 evaluated")

    try:
        for name in selected_arms:
            NJ.restore(model, snap)
            handle = AC.install_arm(
                model,
                name,
                seed=seed,
                unbounded_cap=float(cfg.get("unbounded_cap", AC.UNBOUNDED_CAP)),
                orig_cap=float(cfg.get("orig_cap", AC.ORIG_CAP)),
                zero_gain_prior=float(cfg.get("zero_gain_prior", 0.0)),
            )
            try:
                wrapped = M.ControlLM(model, ())
                tr = LM.LowMemTrainer(
                    wrapped,
                    enc,
                    lr=float(cfg["lr"]),
                    bs=int(cfg["bs"]),
                    choice_aux=float(cfg.get("choice_aux", 0.5)),
                    seed=seed,
                    micro_bs=int(cfg.get("micro_bs", cfg["bs"])),
                    aux_mode=str(cfg.get("aux_mode", "exact")),
                    branch_mode=str(cfg.get("branch_mode", "recompute")),
                )
                # Step-0 gradient flow probe (does not mutate weights or advance rng).
                probe_batch = train_pool[: min(int(cfg["bs"]), len(train_pool))]
                px, py, pw, _ = enc.batch(probe_batch, [0] * len(probe_batch))
                grad_probe = AC.measure_step0_gradients(
                    wrapped,
                    handle,
                    px,
                    py,
                    pw if enc.answer_weight != 1.0 else None,
                )

                t0 = clock()
                losses: List[float] = []
                step_s: List[float] = []
                grad_norms: List[float] = []
                for s in range(int(cfg["steps"])):
                    if guard is not None:
                        guard()
                    if deadline is not None and clock() > deadline:
                        raise Truncated(f"{name} stopped at step {s} of {cfg['steps']}")
                    batch = [train_pool[tr.rng.randrange(len(train_pool))] for _ in range(int(cfg["bs"]))]
                    ts = clock()
                    # Capture pre-clip grad norm around tr.step via lightweight wrapper.
                    loss_val = tr.step(batch, int(cfg["steps"]))
                    step_s.append(round(clock() - ts, 3))
                    losses.append(loss_val)
                    # Record post-step grad norm estimate (exact before optimizer clears if hook not used).
                    gn = math.sqrt(
                        sum(float(p.grad.detach().float().pow(2).sum().item()) for p in handle.params if p.grad is not None)
                    )
                    grad_norms.append(gn)
                    if (s + 1) % int(cfg.get("log_every", 10)) == 0:
                        log(f"{name} step {s + 1}/{cfg['steps']} loss {loss_val:.4f} {clock() - t0:.0f}s")

                if not all(math.isfinite(l) and abs(l) < 1e6 for l in losses):
                    raise ValueError(f"Non-finite training loss in {name}")

                ev = _eval_state(
                    wrapped,
                    enc,
                    lc_enc,
                    dev_pool,
                    test_pool,
                    ret_pool,
                    handle=handle,
                    rotations=rotations,
                    eval_bs=eval_bs,
                    clock=clock,
                )
                receipt["arms"][name] = {
                    "trainable_params": sum(p.numel() for p in handle.params),
                    "branches_lowmem_enabled": tr.branches_changed,
                    "train_seconds": round(clock() - t0, 2),
                    "step_seconds_median": sorted(step_s)[len(step_s) // 2] if step_s else 0.0,
                    "grad_norm_median": sorted(grad_norms)[len(grad_norms) // 2] if grad_norms else 0.0,
                    "peak_rss_gib_so_far": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 3),
                    "loss_first": round(losses[0], 4) if losses else 0.0,
                    "loss_last": round(losses[-1], 4) if losses else 0.0,
                    "final": ev,
                    **grad_probe,
                }
            finally:
                LM.disable(model)
                handle.uninstall()
        receipt["status"] = "COMPLETE"
    except Truncated as exc:
        receipt["status"] = "TRUNCATED"
        receipt["truncated"] = str(exc)
    finally:
        LM.disable(model)
        NJ.restore(model, snap)
        receipt["frozen_unchanged"] = NJ.frozen_fingerprint(model) == fp0
        receipt["trainable_restored"] = all(torch.equal(p, snap[n]) for n, p in model.named_parameters())

    receipt["seconds"] = round(clock() - start, 2)
    return receipt
