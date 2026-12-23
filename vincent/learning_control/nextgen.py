"""Next-generation autonomous research cycle on the stand-in testbed (free public CPU only).

One cycle = select the next unit from a pre-registered registry, execute it (exact in-unit checkpoint recovery), evaluate the experiment when all of its
units exist, and let the verdict decide what runs next. Only new hypotheses: gap rounds A and B are consumed and their control records are reused,
never rerun. Nothing here touches private weights, parent checkpoints, Databricks or a GPU, and no result is a claim about the 617M native model.
Pre-registration: docs/research_intelligence/NEXTGEN_PREREG_20261223.md. Selection and evaluation are stdlib only; torch is imported inside run_unit."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = 1
CONTROL_RECORDS = "experiments/learning_control/results/gapb_gapB.json"
WEIGHTS = {1: 3.0, 2: 3.0}                     # token classes number_copy and number_derived, the weights of the native cdr arm
DOSE = {"cd2": 2.0, "cd2_null": 2.0}           # follow-up dose arm; every other arm uses WEIGHTS
GAIN, MARGIN = 0.03, 0.015
CHECKPOINT_EVERY = 100
# arm -> (matched null flag, rehearsal). cdr mirrors the native campaign (weights plus true response rehearsal at one example per four).
ARMS = {"cdr": (False, True), "cdr_null": (True, True), "cd": (False, False), "cd_null": (True, False),
        "cd2": (False, False), "cd2_null": (True, False)}
SEEDS = {"native160": (0, 1, 2, 3, 4), "long": (0, 1, 2)}
# order is priority. requires: (experiment, "DECIDED" or "SUPPORTED")
EXPERIMENTS = (
    {"id": "cdr-native160", "protocol": "native160", "arm": "cdr", "null": "cdr_null", "requires": None},
    {"id": "cd-native160", "protocol": "native160", "arm": "cd", "null": "cd_null", "requires": ("cdr-native160", "DECIDED")},
    {"id": "cdr-long", "protocol": "long", "arm": "cdr", "null": "cdr_null", "requires": ("cdr-native160", "SUPPORTED")},
    {"id": "cd-long", "protocol": "long", "arm": "cd", "null": "cd_null", "requires": ("cd-native160", "SUPPORTED")},
    {"id": "cd2-native160", "protocol": "native160", "arm": "cd2", "null": "cd2_null", "requires": ("cd-native160", "DECIDED")},
    {"id": "cd2-long", "protocol": "long", "arm": "cd2", "null": "cd2_null", "requires": ("cd2-native160", "SUPPORTED")},
)


def weights(arm: str) -> Dict[int, float]:
    return dict.fromkeys(WEIGHTS, DOSE[arm]) if arm in DOSE else dict(WEIGHTS)


def new_state() -> Dict[str, Any]:
    return {"schema": SCHEMA, "records": {}, "verdicts": {}, "hold": None}


def unit_id(protocol: str, arm: str, seed: int) -> str:
    return f"{protocol}-{arm}-s{seed}"


def units(exp: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"id": unit_id(exp["protocol"], a, s), "experiment": exp["id"], "protocol": exp["protocol"], "arm": a, "seed": s}
            for s in SEEDS[exp["protocol"]] for a in (exp["arm"], exp["null"])]


def _eligible(exp: Dict[str, Any], verdicts: Dict[str, Any]) -> bool:
    if exp["id"] in verdicts:
        return False
    if exp["requires"] is None:
        return True
    name, need = exp["requires"]
    got = verdicts.get(name)
    return got is not None and (need == "DECIDED" or got["status"] == need)


def select(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The next unit to execute, or None (hold, or every eligible experiment decided). Never names a unit that already has a record."""
    if state.get("hold"):
        return None
    for exp in EXPERIMENTS:
        if _eligible(exp, state["verdicts"]):
            for u in units(exp):
                if u["id"] not in state["records"]:
                    return u
    return None


def get(rec: Dict[str, Any], name: str) -> float:
    f = rec["final"]
    if name == "retention_ce":
        return f["retention"]["response_ce"]
    if name == "template_acc":
        return f["tf"]["acc_by_class"]["template"]
    if name in ("copy_number_acc", "derived_number_acc", "content_exact", "format_exact", "full_exact"):
        return f["reasoning"][name]
    return f["tf"][name]


def decide(exp: Dict[str, Any], records: Dict[str, Any], controls: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Fixed rule (same bar as gap round B, target content_acc). None while any unit or control is missing."""
    seeds = SEEDS[exp["protocol"]]
    rows = []
    for s in seeds:
        a = records.get(unit_id(exp["protocol"], exp["arm"], s))
        n = records.get(unit_id(exp["protocol"], exp["null"], s))
        c = controls.get(unit_id(exp["protocol"], "control", s))
        if not (a and n and c):
            return None
        rows.append((a, n, c))
    five = len(seeds) == 5
    delta = lambda name: [get(a, name) - get(c, name) for a, _, c in rows]
    gain = delta("content_acc")
    margin = [get(a, "content_acc") - get(n, "content_acc") for a, n, _ in rows]
    checks = {"mean_gain": statistics.mean(gain) >= GAIN, "gain_seeds": sum(g > 0 for g in gain) >= (4 if five else 3),
              "mean_margin": statistics.mean(margin) >= MARGIN, "margin_seeds": sum(m > 0 for m in margin) >= (4 if five else 2),
              "template_guard": statistics.mean(delta("template_acc")) >= (-0.03 if five else -0.01),
              "content_exact_guard": statistics.mean(delta("content_exact")) >= -0.01}
    if five:
        checks["retention_guard"] = statistics.mean(delta("retention_ce")) <= 0.10
    means = {k: round(statistics.mean(delta(k)), 4) for k in ("content_acc", "copy_number_acc", "derived_number_acc", "template_acc", "content_exact",
                                                             "full_exact", "retention_ce")}
    return {"experiment": exp["id"], "status": "SUPPORTED" if all(checks.values()) else "NOT_SUPPORTED", "checks": checks,
            "mean_delta_vs_control": means, "mean_margin_vs_null": round(statistics.mean(margin), 4), "seeds": list(seeds),
            "scope": "stand-in testbed only; not a native model result"}


def advance(state: Dict[str, Any], controls: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Record every verdict that became decidable. Verdicts are final: a decided experiment is never reopened."""
    new = []
    for exp in EXPERIMENTS:
        if _eligible(exp, state["verdicts"]):
            v = decide(exp, state["records"], controls)
            if v:
                state["verdicts"][exp["id"]] = v
                new.append(v)
    return new


def load_controls(path: Path) -> Dict[str, Any]:
    out = {}
    for r in json.loads(Path(path).read_text()):
        if r["arm"] == "control" and r["protocol"] in SEEDS:
            out[unit_id(r["protocol"], "control", r["seed"])] = r
    return out


def matched_start(step0: Dict[str, Any], control: Dict[str, Any]) -> bool:
    """An arm must start from the recorded control's exact step 0 measurements (same init and evaluation data), else the comparison is invalid."""
    ref = control["history"][0]
    pairs = [(step0["tf"][k], ref["tf"][k]) for k in ("ce", "token_acc", "content_acc")]
    pairs.append((step0["retention"]["response_ce"], ref["retention"]["response_ce"]))
    return all(abs(a - b) <= 2e-3 for a, b in pairs)


# ---------------------------------------------------------------------------------------------- execution
def _trainer(arm: str, model, cm, enc, enc_letter, pool, *, lr: float, bs: int, seed: int):
    from . import gap as G, gapb as GB
    null, rehearse = ARMS[arm]
    k = max(1, bs // 4) if rehearse else 0

    class Trainer(GB.WeightTrainer):
        def __init__(self):
            G.GapTrainer.__init__(self, model, enc, cm, "control", lr=lr, bs=bs, seed=seed, extra_pool=pool, enc_letter=enc_letter)
            self.wmap, self.null = weights(arm), null

        def _loss(self, tasks, rots):
            rows, x, y = self._rows(tasks, rots, self.cm)
            loss = self.model(x, labels=y, token_weights=self._weights(rows, x))["loss"]
            if k:
                pick = [self.extra_pool[self.aux_rng.randrange(len(self.extra_pool))] for _ in range(k)]
                if null:
                    pick = [G.shuffled_label_task(t, self.aux_rng) for t in pick]
                turns = [self.aux_rng.randrange(4) for _ in pick]
                _, ex, ey = self._rows(pick, turns, G.ClassMap_for(self.enc_letter, "rt"))
                loss = loss + self.model(ex, labels=ey)["loss"]
                self.extra_tokens += int((ey != -100).sum())
            return loss

    return Trainer()


def _save(path: Path, model, tr, extra: Dict[str, Any]) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}, "opt": tr.opt.state_dict(),
                "rng": tr.rng.getstate(), "aux_rng": tr.aux_rng.getstate(), "step": tr.step_count, "extra_tokens": tr.extra_tokens, **extra}, tmp)
    os.replace(tmp, path)


def _load(path: Path, model, tr) -> Dict[str, Any]:
    import torch
    ck = torch.load(path, weights_only=True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(ck["model"]):
        raise ValueError("checkpoint parameter set mismatch")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(ck["model"][n])
    tr.opt.load_state_dict(ck["opt"])
    tr.rng.setstate(ck["rng"])
    tr.aux_rng.setstate(ck["aux_rng"])
    tr.step_count, tr.extra_tokens = ck["step"], ck["extra_tokens"]
    return ck


def run_unit(unit: Dict[str, Any], ckpt_dir: Path, *, deadline: Optional[float] = None, source: str = "", steps: Optional[int] = None,
             n_train: Optional[int] = None, n_tf: int = 128, clock=time.time) -> Optional[Dict[str, Any]]:
    """Execute one unit, resuming its checkpoint if one exists for the same unit and source. Returns None when the deadline arrives first
    (checkpoint written). steps/n_train/n_tf overrides are for tests; the cycle never passes them."""
    import torch
    from experiments.native_diagnostic_v2 import tasks as V2
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    from . import control as C, gap as G, gapb as GB, mechanisms as M
    torch.set_num_threads(1)
    protocol, arm, seed = unit["protocol"], unit["arm"], unit["seed"]
    P = dict(G.PROTOCOLS[protocol])
    total = steps or P["steps"]
    t0 = clock()
    tok = get_tokenizer()
    d = G.build_data(seed, n_train or P["n_train"])
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    cm = G.ClassMap(enc)
    model = GB.BankLM(build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=256).base, "normal")
    tr = _trainer(arm, model, cm, enc, enc_letter, d["pool"], lr=P["lr"], bs=P["bs"], seed=seed)
    gen = bool(P["gen_at"])

    def measure(done: bool):
        return GB._measure(model, cm, enc, enc_letter, d["wide"], d["dev_small"], d["ev_v2"], gen=done and gen, steps_done=tr.step_count,
                           bs=P["bs"], n_tf=n_tf if done else min(64, n_tf), posthoc=False)

    ck_path = Path(ckpt_dir) / (unit["id"] + ".pt")
    resumed, seconds, step0 = 0, 0.0, None
    if ck_path.exists():
        try:
            import torch as _t
            head = _t.load(ck_path, weights_only=True)
            if head["uid"] == unit["id"] and head["source"] == source and head["total"] == total:
                ck = _load(ck_path, model, tr)
                step0, resumed, seconds = json.loads(ck["step0"]), ck["step"], ck["seconds"]
        except (OSError, ValueError, KeyError, RuntimeError) as e:
            print("CHECKPOINT_REJECTED", type(e).__name__, flush=True)
            return run_unit(unit, _discard(ck_path), deadline=deadline, source=source, steps=steps, n_train=n_train, n_tf=n_tf, clock=clock)
    if step0 is None:
        step0 = measure(False)
    extra = lambda: {"uid": unit["id"], "source": source, "total": total, "step0": json.dumps(step0), "seconds": seconds + clock() - t0}
    train = d["train"]
    while tr.step_count < total:
        if deadline is not None and clock() >= deadline:
            _save(ck_path, model, tr, extra())
            return None
        tr.step([train[tr.rng.randrange(len(train))] for _ in range(P["bs"])], total)
        if tr.step_count % CHECKPOINT_EVERY == 0 and tr.step_count < total:
            _save(ck_path, model, tr, extra())
    final = measure(True)
    ck_path.unlink(missing_ok=True)
    keep = ("ce", "token_acc", "content_acc", "acc_by_class", "letter_acc_given_gold", "exact_tf")
    slim = lambda h: {"tf": {k: h["tf"][k] for k in keep if k in h["tf"]}, "reasoning": h["reasoning"], "retention": h["retention"],
                      **({"v2_generation": h["v2_generation"]} if "v2_generation" in h else {})}
    return {**unit, "steps": total, "final": slim(final), "step0": slim(step0), "extra_tokens": tr.extra_tokens, "resumed_from_step": resumed,
            "seconds": round(seconds + clock() - t0, 1), "source": source}


def _discard(path: Path) -> Path:
    path.unlink(missing_ok=True)
    return path.parent


# ---------------------------------------------------------------------------------------------- cycle (one unit per call, the caller persists)
def cycle(state: Dict[str, Any], controls: Dict[str, Any], ckpt_dir: Path, *, deadline: Optional[float], source: str, runner=run_unit) -> Dict[str, Any]:
    """{"action": "RECORDED"|"CHECKPOINTED"|"IDLE"|"HOLD", ...}. Mutates state; duplicate units are impossible because select skips recorded ones."""
    if state.get("schema") != SCHEMA:
        raise ValueError("state schema")
    early = advance(state, controls)
    unit = select(state)
    if unit is None:
        if state.get("hold"):
            return {"action": "HOLD", "reason": state["hold"]}
        return {"action": "IDLE", "reason": "registry_exhausted", "verdicts": early}
    record = runner(unit, ckpt_dir, deadline=deadline, source=source)
    if record is None:
        return {"action": "CHECKPOINTED", "unit": unit["id"], "verdicts": early}
    control = controls[unit_id(unit["protocol"], "control", unit["seed"])]
    if not matched_start(record["step0"], control):
        state["hold"] = f"unmatched start for {unit['id']}: recorded control and this environment differ"
        return {"action": "HOLD", "reason": state["hold"]}
    state["records"][unit["id"]] = record
    return {"action": "RECORDED", "unit": unit["id"], "content_acc": record["final"]["tf"]["content_acc"], "verdicts": early + advance(state, controls)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("plan", "step"))
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--budget-seconds", type=float, default=1800)
    ap.add_argument("--source", default=os.environ.get("NEXTGEN_SOURCE", ""))
    ap.add_argument("--controls", default=str(Path(__file__).resolve().parents[2] / CONTROL_RECORDS))
    a = ap.parse_args(argv)
    path = Path(a.state)
    state = json.loads(path.read_text()) if path.exists() else new_state()
    if a.command == "plan":
        controls = load_controls(Path(a.controls))
        advance(state, controls)
        unit = select(state)
        print(json.dumps({"pending": unit is not None, "unit": unit["id"] if unit else None, "records": len(state["records"]),
                          "verdicts": {k: v["status"] for k, v in state["verdicts"].items()}}))
        return
    out = cycle(state, load_controls(Path(a.controls)), Path(a.checkpoints), deadline=time.time() + a.budget_seconds, source=a.source)
    tmp = path.with_suffix(".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
