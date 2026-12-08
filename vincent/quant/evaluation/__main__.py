"""CLI for quant evaluation.

  python -m vincent.quant.evaluation build-sets --out data/quant/eval/test_v1 --kind frozen --split test --seed 7 \
      --n-per-family 32 --holdout-spec configs/quant_holdout.json
  python -m vincent.quant.evaluation contamination --set data/quant/eval/test_v1 --train train.jsonl --out contam.json
  python -m vincent.quant.evaluation run --set data/quant/eval/test_v1 --train train.jsonl --scripted 0.7 --out runs/q/h
      (harness validation)  |  --replay outputs.jsonl --replay-id cand  |  --models FILE --model-id ID \
      --allow-provider-calls --max-requests N --max-tokens N --max-usd 0   (nothing is sent without the flag + caps)
  python -m vincent.quant.evaluation run --fresh --seed 123 ...   (fresh randomized instances; seed recorded)
  python -m vincent.quant.evaluation gate --set DIR --base RUN --candidate RUN --contamination C.json \
      --selection-log S.json --out gate.json      (exit 0 promotable, 3 not promotable)
  python -m vincent.quant.evaluation gate --fixture runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json
  python -m vincent.quant.evaluation compare BEFORE_RUN AFTER_RUN
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from ...benchmarks.realeval import harness as H
from . import backends as B
from . import contamination as QC
from . import datasets as D
from . import gates as G
from . import runner as R
from .protocol import DEFAULT_FAMILIES, load_families


def _load_struct(path: Path):
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def _spec(a) -> D.HoldoutSpec:
    spec = D.HoldoutSpec.from_json(_load_struct(a.holdout_spec) if a.holdout_spec else None)
    if a.holdout_families:
        spec.families = sorted(set(spec.families) | {x.strip() for x in a.holdout_families.split(",") if x.strip()})
    if a.training_cutoff:
        spec.training_cutoff = a.training_cutoff
    if a.require_holdout_axis:
        spec.require_holdout_axis = True
    return spec


def _set_args(p) -> None:
    p.add_argument("--families", default=DEFAULT_FAMILIES, help="module:attr of the family registry")
    p.add_argument("--kind", choices=D.KINDS, default="frozen")
    p.add_argument("--split", default="test")
    p.add_argument("--seed", type=int)
    p.add_argument("--n-per-family", type=int, default=16)
    p.add_argument("--only", help="comma list of families")
    p.add_argument("--holdout-spec", type=Path, help="JSON/YAML HoldoutSpec")
    p.add_argument("--holdout-families")
    p.add_argument("--training-cutoff", help="ISO date; grounded items dated later are temporal holdout")
    p.add_argument("--require-holdout-axis", action="store_true")
    p.add_argument("--probe-train", type=int, default=200,
                   help="items per family sampled from the train split to measure empirical train support (0 = off)")


def _build(a, fams):
    only = [x.strip() for x in a.only.split(",")] if a.only else None
    probe = D.probe_train_support(fams, a.probe_train) if a.probe_train > 0 else None
    return D.build_eval_set(fams, _spec(a), kind=a.kind, split=a.split, seed=a.seed, n_per_family=a.n_per_family,
                            only=only, probe=probe)


def _backend(a):
    if a.scripted is not None:
        return B.ScriptedQuantBackend(a.scripted, seed=a.backend_seed)
    if a.replay:
        return B.ReplayBackend.from_jsonl(a.replay, id=a.replay_id or "replay", model=a.replay_model or "",
                                          revision=a.revision)
    if not a.models:
        raise SystemExit("error: pass --scripted P, --replay FILE or --models FILE")
    specs = H.load_models(a.models)
    spec = next((s for s in specs if s.id == a.model_id), None) if a.model_id else specs[0]
    if spec is None:
        raise SystemExit(f"error: no model {a.model_id!r} in {a.models}")
    if not a.allow_provider_calls:
        print(json.dumps({"refused": "no requests sent: pass --allow-provider-calls with --max-requests, --max-tokens "
                          "and --max-usd", "model": spec.public()}, indent=1))
        raise SystemExit(2)
    if a.max_requests is None or a.max_tokens is None or a.max_usd is None:
        raise SystemExit("error: --allow-provider-calls requires --max-requests, --max-tokens and --max-usd")
    return B.OpenAIBackend(spec, H.Budget(a.max_requests, a.max_tokens, a.max_usd), allow_provider_calls=True,
                           revision=a.revision)


def _compare(before: Path, after: Path) -> dict:
    from .stats import compare_module
    mod = compare_module()
    rb, ra = R.load_run(before), R.load_run(after)
    res = mod.compare(mod.load(str(Path(before) / "journal.jsonl"), rb["report"]["backend"]["id"]),
                      mod.load(str(Path(after) / "journal.jsonl"), ra["report"]["backend"]["id"]))
    b = {r["item"]: r for r in rb["rows"]}
    trans = Counter(f"{b[r['item']]['error_class']}->{r['error_class']}" for r in ra["rows"] if r["item"] in b
                    and b[r["item"]]["error_class"] != r["error_class"])
    same_set = rb["report"]["eval_set"]["set_id"] == ra["report"]["eval_set"]["set_id"]
    res.update(same_eval_set=same_set, error_class_transitions=dict(trans.most_common()),
               loss={"before": rb["report"]["summary"]["loss"], "after": ra["report"]["summary"]["loss"]},
               format_error_rate={"before": rb["report"]["summary"]["overall"]["format_error_rate"],
                                  "after": ra["report"]["summary"]["overall"]["format_error_rate"]},
               note="descriptive comparison only; promotion requires `gate`")
    kinds = {rb["report"]["eval_set"]["kind"]: rb, ra["report"]["eval_set"]["kind"]: ra}
    if not same_set and set(kinds) == {"frozen", "fresh"}:          # memorization probe: frozen vs regenerated items
        from ...evalsuite.contamination import perturbation_gap
        res["perturbation_gap"] = perturbation_gap([float(r["correct"]) for r in kinds["frozen"]["rows"]],
                                                   [float(r["correct"]) for r in kinds["fresh"]["rows"]])
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m vincent.quant.evaluation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-sets")
    _set_args(b)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("contamination")
    c.add_argument("--set", type=Path, required=True)
    c.add_argument("--train", type=Path, action="append", default=[])
    c.add_argument("--max-flagged-fraction", type=float, default=0.0)
    c.add_argument("--out", type=Path)
    r = sub.add_parser("run")
    _set_args(r)
    r.add_argument("--set", type=Path, help="frozen eval set directory")
    r.add_argument("--fresh", action="store_true", help="build fresh randomized instances for this run")
    r.add_argument("--train", type=Path, action="append", default=[], help="training JSONL for contamination checks")
    r.add_argument("--max-flagged-fraction", type=float, default=0.0)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--scripted", type=float)
    r.add_argument("--backend-seed", type=int, default=0)
    r.add_argument("--replay", type=Path)
    r.add_argument("--replay-id")
    r.add_argument("--replay-model")
    r.add_argument("--models", type=Path)
    r.add_argument("--model-id")
    r.add_argument("--revision", default="")
    r.add_argument("--allow-provider-calls", action="store_true")
    r.add_argument("--max-requests", type=int)
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--max-usd", type=float)
    r.add_argument("--losses", type=Path, help="JSON {item_id: assistant-only eval loss}")
    r.add_argument("--system", default="")
    r.add_argument("--max-output-chars", type=int, default=R.MAX_OUTPUT_CHARS)
    g = sub.add_parser("gate")
    g.add_argument("--fixture", type=Path, help="archived owner report (regression fixture)")
    g.add_argument("--set", type=Path)
    g.add_argument("--base", type=Path)
    g.add_argument("--candidate", type=Path)
    g.add_argument("--contamination", type=Path)
    g.add_argument("--selection-log", type=Path)
    g.add_argument("--config", type=Path, help="JSON GateConfig overrides")
    g.add_argument("--out", type=Path)
    m = sub.add_parser("compare")
    m.add_argument("before", type=Path)
    m.add_argument("after", type=Path)
    m.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    code = 0
    if a.cmd == "build-sets":
        es = _build(a, load_families(a.families))
        D.write_eval_set(es, a.out)
        res = {k: es.manifest[k] for k in ("set_id", "items_sha256", "kind", "split", "seed", "n_items", "families",
                                           "axes", "dropped")}
    elif a.cmd == "contamination":
        res = QC.check(D.load_eval_set(a.set), a.train, QC.Thresholds(max_flagged_fraction=a.max_flagged_fraction))
        code = 0 if res["passed"] else 4
    elif a.cmd == "run":
        fams = load_families(a.families)
        if a.fresh == bool(a.set):
            raise SystemExit("error: pass exactly one of --set DIR or --fresh")
        backend = _backend(a)                                        # refuses provider calls before anything else
        if a.fresh:
            a.kind = "fresh"
            es = _build(a, fams)
            D.write_eval_set(es, a.out / "eval_set")
        else:
            es = D.load_eval_set(a.set)
        cont = QC.check(es, a.train, QC.Thresholds(max_flagged_fraction=a.max_flagged_fraction))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "contamination.json").write_text(json.dumps(cont, indent=1) + "\n", encoding="utf-8")
        if not cont["passed"]:
            print(json.dumps({"refused": "contaminated or unchecked eval set; nothing scored", "reasons": cont["reasons"]},
                             indent=1))
            return 4
        losses = json.loads(a.losses.read_text(encoding="utf-8")) if a.losses else None
        rep = R.run(backend, es, a.out, families=fams, contamination=cont, losses=losses, system=a.system,
                    max_output_chars=a.max_output_chars,
                    on_unit=lambda row: print(f"{row['key']}: {row['error_class']}", file=sys.stderr))
        res = {k: rep[k] for k in ("evidence", "complete", "units_done", "units_total", "stopped", "report_sha256")}
        res["overall"] = {k: rep["summary"]["overall"][k] for k in ("n", "correct", "accuracy", "wilson95",
                                                                    "format_error_rate")}
    elif a.cmd == "gate":
        cfg = G.GateConfig(**_load_struct(a.config)) if a.config else G.GateConfig()
        if a.fixture:
            base, cand = G.reported_fixture(a.fixture)
            res = G.evaluate(base, cand, eval_set=None, contamination=None, selection_log=None, config=cfg)
        else:
            if not (a.set and a.base and a.candidate):
                raise SystemExit("error: gate needs --set, --base and --candidate (or --fixture)")
            res = G.evaluate(R.load_run(a.base), R.load_run(a.candidate), eval_set=D.load_eval_set(a.set),
                             contamination=_load_struct(a.contamination) if a.contamination else None,
                             selection_log=_load_struct(a.selection_log) if a.selection_log else None, config=cfg)
        code = 0 if res["promotable"] else 3
    else:
        res = _compare(a.before, a.after)
    text = json.dumps(res, indent=1, default=str)
    if getattr(a, "out", None) and a.cmd in ("contamination", "gate", "compare"):
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
