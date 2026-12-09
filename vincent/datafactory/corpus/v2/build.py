"""Build corpus v2: v1 families re-drawn under a per-signature cap + the new v2 families, fully re-verified.

    python -m vincent.datafactory.corpus.v2.build --out data/corpus/v2 --seed 2

Pipeline (deterministic given ``--seed``; no network, no model):
  1. per family, draw from disjoint seed namespaces (``corpus-v2:train:*`` / ``corpus-v2:eval:*``; v1 families use the v1
     drawer under ``corpus-v1:{split}:{seed}``), templates held out for eval by the v1 hash rule;
  2. per-structural-signature cap (``--cap`` train, ``--eval-cap`` eval): a family stops when ``--patience`` draws in a
     row only hit full signatures -- template variation can add at most ``cap`` items per structure;
  3. verification: v2 items must agree with their independent oracle (:mod:`.oracles`), their reply verifier must accept
     the reference and reject every reward-hack probe; code items run in the batched sandbox (reference passes all
     cases, the wrong / mutated solution and the hard-coded-visible cheat fail); self-correction items additionally
     require the flawed attempt to FAIL the verifier;
  4. exact dedupe across v1+v2 (both splits), MinHash near-dup within each split, benchmark 8-gram decontamination;
  5. strict separation: v2 eval items that match v1 train are dropped; v2 train is filtered by the v1 AND v2 eval guards;
  6. difficulty: per-family quintile buckets of the raw solver cost; curriculum schedules (:mod:`.curriculum`);
  7. provenance per item (generator, seed, level, variant, license) and a regeneration audit on every item.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ...dedupe import Deduper
from ...generators.checks import code_batch
from .. import build as v1build
from ..diversity import family_diversity, signature as v1_signature
from ..families import FAMILIES as V1_FAMILIES
from ..guard import EvalGuard, MultiGuard, prompt_hash
from ..verify import check_reply, hack_probes
from . import algos, compose, logic, math_adv, oracles, planning, science, selfcorrect, swe

CORPUS = "vincent-verified-corpus"
VERSION = "2.0.0"
SCHEMA = 2
LICENSE = {"id": "repo:vincent-ai", "terms": "proprietary-internal (same terms as the repository; the repo has no LICENSE file)",
           "licenses_yaml_dataset": "vincent-operator-authored", "source": "synthetic:vincent-generators", "external_text": False}
EVAL_FRAME = v1build.EVAL_FRAME
TRAIN_FRAMES = v1build.TRAIN_FRAMES

# family -> (generator, domain, variant name or None, variant period)
V2: Dict[str, Tuple[Callable, str, Optional[str], int]] = {
    "math2.number_theory": (math_adv.with_distractor(math_adv.number_theory), "math", "distractor", 6),
    "math2.combinatorics": (math_adv.with_distractor(math_adv.combinatorics), "math", "distractor", 6),
    "math2.linear_algebra": (math_adv.linear_algebra, "math", None, 0),
    "math2.calculus": (math_adv.calculus, "math", None, 0),
    "math2.probability": (math_adv.with_distractor(math_adv.probability), "math", "distractor", 6),
    "algo.code": (algos.algo, "code", None, 0),
    "science2.physics": (science.physics, "science", "distractor", 6),
    "science2.chemistry": (science.chemistry, "science", "distractor", 6),
    "swe.module": (swe.swe, "code", None, 0),
    "logic2.sat": (logic.sat, "logic", "unsat", 8),
    "logic2.seating": (logic.seating, "logic", "shuffled", 6),
    "planning2.sliding": (planning.sliding, "planning", "unreachable", 8),
    "planning2.lights": (planning.lights, "planning", None, 0),
    "planning2.hanoi": (planning.hanoi, "planning", None, 0),
    "multistep.compose": (compose.multistep, "multistep", None, 0),
    "selfcorrect.mixed": (selfcorrect.selfcorrect, "selfcorrect", None, 0),
}
GEN_PATH = {f: f"{fn.__module__}:{getattr(fn, '__qualname__', fn.__name__)}" for f, (fn, *_r) in V2.items()}
GEN_PATH.update({"math2.number_theory": "vincent.datafactory.corpus.v2.math_adv:number_theory+distractor",
                 "math2.combinatorics": "vincent.datafactory.corpus.v2.math_adv:combinatorics+distractor",
                 "math2.probability": "vincent.datafactory.corpus.v2.math_adv:probability+distractor"})


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def sig_of(family: str, structure: str) -> str:
    return hashlib.sha256(f"{family}\x1f{structure}".encode()).hexdigest()[:16]


def variant_for(family: str, i: int) -> str:
    _fn, _d, var, every = V2[family]
    return var if var and every and i % every == every - 1 else "base"


def generate_v2(family: str, seed: str, level: int, variant: str) -> Dict[str, Any]:
    return V2[family][0](random.Random(seed), level, variant)


def eval_templates_v2(family: str, seed: int, probe: int = 200) -> set:
    seen = set()
    for i in range(probe):
        seen.add(generate_v2(family, f"corpus-v2:probe:{seed}:{family}:{i}", i % 5, "base")["template"])
    ev = {t for t in seen if _h(f"corpus-v2:{t}") % 4 == 0}
    if len(seen) >= 2 and (not ev or ev == seen):
        ev = {min(seen, key=lambda t: _h(f"corpus-v2:{t}"))}
    return ev if len(seen) >= 2 else set()


def _oracle_ok(view: Dict[str, Any]) -> Tuple[bool, str]:
    if not view.get("oracle"):
        return True, "verifier recomputes the optimum itself (plan2)"
    try:
        got = oracles.run(view["oracle"])
    except Exception as exc:  # noqa: BLE001
        return False, f"oracle error {type(exc).__name__}: {exc}"
    v = view["verifier"]
    if got is True or got is False:
        return bool(got), "oracle check"
    if v["kind"] in ("math_exact", "numeric"):
        return Fraction(v["answer"]) == Fraction(got), f"oracle {got}"
    return v.get("answer") == got, f"oracle {str(got)[:60]}"


def _frame(split: str, i: int) -> Tuple[str, str]:
    if split == "eval":
        return "E", EVAL_FRAME
    k = i % len(TRAIN_FRAMES)
    return str(k), TRAIN_FRAMES[k]


def draw_v2(family: str, split: str, seed: int, budget: int, cap: int, reserved: set, patience: int,
            stats: Counter) -> List[Dict[str, Any]]:
    out, sigs = [], Counter()
    i = misses = 0
    while len(out) < budget and misses < patience and i < budget * 20:
        s = f"corpus-v2:{split}:{seed}:{family}:{i}"
        level, variant = i % 5, variant_for(family, i)
        i += 1
        try:
            view = generate_v2(family, s, level, variant)
        except Exception as exc:  # noqa: BLE001
            stats[f"{split}:generator_error:{family}:{type(exc).__name__}"] += 1
            continue
        if (split == "eval") != (view["template"] in reserved) and reserved:
            stats[f"{split}:template_other_split"] += 1
            continue
        sig = sig_of(family, view["structure"])
        if sigs[sig] >= cap:
            stats[f"{split}:signature_cap:{family}"] += 1
            misses += 1
            continue
        misses = 0
        fid, frame = _frame(split, i)
        item = {"id": "", "split": split, "domain": V2[family][1], "family": family, "template": f"{view['template']}|frame:{fid}",
                "structure": view["structure"], "signature": sig, "variant": variant, "level": level + 1, "seed": s,
                "generator": {"name": GEN_PATH[family], "version": VERSION},
                "provenance": {"generator": GEN_PATH[family], "seed": s, "level": level, "variant": variant, **LICENSE},
                "prompt": frame + view["prompt"], "reference": view["reference"], "verifier": view["verifier"],
                "difficulty": {"cost": view["cost"], "measure": view["cost_measure"]}}
        for k in ("flawed_attempt", "error_type"):
            if k in view:
                item[k] = view[k]
        item["hash"] = prompt_hash(item["prompt"])
        item["id"] = f"{family}:{split}:{item['hash'][:16]}"
        item["_view"] = view
        sigs[sig] += 1
        out.append(item)
    stats[f"{split}:drawn:{family}"] = i
    return out


def verify_v2(items: List[Dict[str, Any]], source_check_every: int, stats: Counter) -> List[Dict[str, Any]]:
    code = [it for it in items if it["verifier"]["kind"] == "code_cases"]
    code_ok: Dict[str, Tuple[bool, str]] = {}
    if code:
        recs = [{"response": it["reference"], "spec": it["_view"]["sandbox"]} for it in code]
        cheat = [{"response": "```python\n" + v1build._hardcode(it) + "```", "spec": {"tests": it["_view"]["sandbox"]["tests"]}}
                 for it in code]
        for it, o, c in zip(code, code_batch(recs), code_batch(cheat)):
            # the cheat record is run as a "reference": it must FAIL (outcome not ok)
            code_ok[it["id"]] = (o.ok and not c.ok, o.detail if not o.ok else ("hard-coded cheat passes" if c.ok else "ok"))
    kept = []
    for it in items:
        split = it["split"]
        ok, why = _oracle_ok(it["_view"])
        if not ok:
            stats[f"{split}:oracle_disagrees:{it['family']}"] += 1
            continue
        if it["verifier"]["kind"] == "code_cases":
            ok, why = code_ok[it["id"]]
            if not ok:
                stats[f"{split}:sandbox_failed:{it['family']}:{why[:40]}"] += 1
                continue
        if it["verifier"]["kind"] != "code_cases" or (source_check_every and _h(it["id"]) % source_check_every == 0):
            for _attempt in range(4):
                good, why = check_reply(it["reference"], it)
                if not str(why).startswith("skipped"):
                    break
                time.sleep(1 + _attempt)
            if not good:
                stats[f"{split}:reference_rejected:{it['family']}:{why[:40]}"] += 1
                continue
            it["_ref_checked"] = True
        if "flawed_attempt" in it and check_reply(it["flawed_attempt"], it)[0]:
            stats[f"{split}:flawed_attempt_passes:{it['family']}"] += 1
            continue
        leaks = [n for n, r in hack_probes(it).items()
                 if not (it["verifier"]["kind"] == "code_cases" and n not in ("empty", "prompt_echo", "prose_only"))
                 and check_reply(r, it)[0]]
        if leaks:
            stats[f"{split}:hackable:{it['family']}:{'+'.join(leaks)}"] += 1
            continue
        kept.append(it)
    return kept


def draw_v1_family(family: str, split: str, seed: int, budget: int, cap: int, patience: int,
                   stats: Counter) -> List[Dict[str, Any]]:
    """v1 families re-drawn with the v1 drawer + verifier, then capped per structural signature."""
    _seen, reserved = v1build.eval_templates(family, seed)
    cand, st = v1build.draw(family, split, seed, budget * 3, reserved)
    stats.update({f"{split}:v1:{k}": v for k, v in st.items()})
    for it in cand:
        if it["verifier"]["kind"] == "code_cases":
            it["_hack_code"] = v1build._hardcode(it)
    kept, st = v1build.independent_verify(cand, source_check_every=1 if split == "eval" else 10)
    stats.update({f"{split}:v1:{k}": v for k, v in st.items()})
    out, sigs, misses = [], Counter(), 0
    for it in kept:
        sig = v1_signature(it)
        if sigs[sig] >= cap:
            stats[f"{split}:signature_cap:{family}"] += 1
            misses += 1
            if misses >= patience:
                break
            continue
        misses = 0
        sigs[sig] += 1
        it["signature"] = sig
        it["structure"] = "v1:" + sig
        it["provenance"] = {"generator": f"vincent.datafactory.generators:{it['generator']['name']}" if not family.startswith("planning.")
                            else f"vincent.datafactory.corpus.planning:{family.split('.')[1]}",
                            "seed": it["seed"], "level": it["level"], "variant": it["variant"], **LICENSE}
        out.append(it)
        if len(out) >= budget:
            break
    return out


def _load(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def regen_check(it: Dict[str, Any]) -> bool:
    """Provenance audit: re-running the recorded generator with the recorded seed reproduces the prompt exactly."""
    if it["family"] in V2:
        view = generate_v2(it["family"], it["seed"], it["provenance"]["level"], it["variant"])
        body = view["prompt"]
    else:
        _d, view = __import__("vincent.datafactory.corpus.families", fromlist=["generate"]).generate(
            it["family"], it["seed"], it["level"], it["variant"])
        body = view["prompt"]
    return it["prompt"].endswith(body)


def build(out: Path, *, seed: int = 2, budget: int = 1800, eval_budget: int = 140, cap: int = 40, eval_cap: int = 3,
          patience: int = 400, families: Optional[List[str]] = None, v1_dir: Path = Path(__file__).resolve().parents[4] / "data" / "corpus" / "v1",
          source_check_every: int = 10, log=print) -> Dict[str, Any]:
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fams = families or (sorted(V1_FAMILIES) + sorted(V2))
    stats: Counter = Counter()
    splits: Dict[str, List[Dict[str, Any]]] = {"eval": [], "train": []}
    template_split = {}
    for split, b, c in (("eval", eval_budget, eval_cap), ("train", budget, cap)):
        for fam in fams:
            if fam in V2:
                res = eval_templates_v2(fam, seed)
                template_split[fam] = sorted(res)
                cand = draw_v2(fam, split, seed, b, c, res, patience, stats)
                kept = verify_v2(cand, 1 if split == "eval" else source_check_every, stats)
            else:
                kept = draw_v1_family(fam, split, seed, b, c, patience, stats)
            splits[split] += kept
            log(f"[{split}] {fam}: kept {len(kept)} ({time.time() - t0:.0f}s)")

    # ---- exact dedupe across v1 (both splits) and v2, near-dup within each v2 split
    v1_train, v1_eval = _load(Path(v1_dir) / "train.jsonl"), _load(Path(v1_dir) / "eval.jsonl")
    seen_hash = {it["hash"]: "v1" for it in v1_train + v1_eval}
    for split in ("eval", "train"):
        deduper, kept = Deduper(threshold=v1build.NEAR_DUP), []
        for it in splits[split]:
            if it["hash"] in seen_hash:
                stats[f"{split}:exact_duplicate{'_of_v1' if seen_hash[it['hash']] == 'v1' else ''}"] += 1
                continue
            if deduper.check_and_add(it["id"], v1build.symbol_text(it["prompt"] + "\n" + it["reference"])) is not None:
                stats[f"{split}:near_duplicate"] += 1
                continue
            seen_hash[it["hash"]] = split
            kept.append(it)
        splits[split] = kept

    # ---- benchmark decontamination
    from ... import train_guard
    from ...decontam import Decontaminator
    bench = Decontaminator(n=v1build.NGRAM)
    bench.add_eval_texts(train_guard.reference_texts(reasoning=True))
    for split in ("eval", "train"):
        kept = []
        for it in splits[split]:
            if bench.contaminated(it["prompt"] + "\n" + it["reference"]):
                stats[f"{split}:benchmark_overlap"] += 1
                continue
            kept.append(it)
        splits[split] = kept

    # ---- strict separation: (a) v2 eval items that v1 TRAIN already covers are dropped
    for _round in range(10):                      # fixpoint: dropping items changes the guard's boilerplate filter
        cand_guard = EvalGuard(splits["eval"])
        hit_eval = {m["eval_id"] for m in (cand_guard.match(r) for r in v1_train) if m}
        if not hit_eval:
            break
        stats["eval:dropped_matching_v1_train"] += len(hit_eval)
        splits["eval"] = [it for it in splits["eval"] if it["id"] not in hit_eval]
    # (b) v2 train filtered by the v1 eval guard and the FINAL v2 eval guard
    guard = MultiGuard([EvalGuard(v1_eval), EvalGuard(splits["eval"])], ["v1", "v2"])
    kept, reasons = [], Counter()
    for it in splits["train"]:
        m = guard.match(it)
        if m:
            reasons[f"{m['split']}:{m['reason']}"] += 1
            continue
        kept.append(it)
    stats.update({f"train:eval_guard_{r}": v for r, v in reasons.items()})
    splits["train"] = kept

    cuts = v1build.bucketize(splits["train"])
    v1build.bucketize(splits["eval"], cuts)

    # ---- invariants (refuse to write otherwise)
    final = MultiGuard([EvalGuard(v1_eval), EvalGuard(splits["eval"])], ["v1", "v2"])
    assert not final.violations(splits["train"]), "v2 train overlaps an eval split"
    assert not EvalGuard(splits["eval"]).violations(v1_train), "v2 eval overlaps v1 train"
    assert not ({t["seed"] for t in splits["train"]} & {t["seed"] for t in splits["eval"]}), "seeds shared"
    assert not ({t["hash"] for t in splits["train"]} & {t["hash"] for t in splits["eval"]}), "prompts shared"
    tr_t = {t["template"] for t in splits["train"]}
    assert not (tr_t & {t["template"] for t in splits["eval"]}), "templates shared"

    # ---- provenance: every item regenerates bit-identically from (generator, seed, level, variant)
    regen_fail = [it["id"] for s in splits.values() for it in s if not regen_check(it)]
    assert not regen_fail, f"{len(regen_fail)} items do not regenerate from their provenance, e.g. {regen_fail[:3]}"

    files = {}
    for split in ("train", "eval"):
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(_strip(it), sort_keys=True, ensure_ascii=False) + "\n" for it in splits[split]),
                        encoding="utf-8")
        files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
                            "items": len(splits[split])}
    report = quality_report(splits, stats, cap, time.time() - t0)
    manifest = {"corpus": CORPUS, "version": VERSION, "schema": SCHEMA, "seed": seed,
                "config": {"budget": budget, "eval_budget": eval_budget, "cap": cap, "eval_cap": eval_cap, "patience": patience,
                           "families": fams, "near_dup_threshold": v1build.NEAR_DUP, "source_check_every": source_check_every},
                "files": files,
                "item_set_sha256": {s: hashlib.sha256("\n".join(sorted(it["hash"] for it in splits[s])).encode()).hexdigest()
                                    for s in splits},
                "dataset_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                "guard": {"ngram": v1build.NGRAM, "boilerplate_df": v1build.BOILERPLATE_DF, "containment": v1build.CONTAINMENT,
                          "eval_seed_namespace": "corpus-v2:eval:* / corpus-v1:eval:<seed>:*",
                          "train_seed_namespace": "corpus-v2:train:* / corpus-v1:train:<seed>:*",
                          "also_guarded_by": "data/corpus/v1 eval split"},
                "template_split_v2": template_split, "difficulty_cuts": cuts, "license": LICENSE,
                "generators": GEN_PATH,
                "regenerate": (f"python -m vincent.datafactory.corpus.v2.build --out {out} --seed {seed} --budget {budget} "
                               f"--eval-budget {eval_budget} --cap {cap} --eval-cap {eval_cap} --patience {patience}")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "quality_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    from .curriculum import write_schedules
    manifest["curricula"] = write_schedules(splits["train"], out / "curricula")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "CARD.md").write_text(card(manifest, report), encoding="utf-8")
    return {"manifest": manifest, "report": report}


def _strip(it: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in it.items() if not k.startswith("_")}


def quality_report(splits, stats, cap, seconds) -> Dict[str, Any]:
    rep: Dict[str, Any] = {"build_seconds": round(seconds, 1), "pipeline_counts": dict(sorted(stats.items()))}
    for split, rows in splits.items():
        fam = Counter(it["family"] for it in rows)
        div = family_diversity(rows, cap=cap, minhash=(split == "train"))
        rep[split] = {
            "items": len(rows), "by_domain": dict(Counter(it["domain"] for it in rows)), "by_family": dict(sorted(fam.items())),
            "by_variant": dict(Counter(it["variant"] for it in rows)),
            "difficulty_overall": dict(sorted(Counter(it["difficulty"]["bucket"] for it in rows).items())),
            "difficulty_histogram": {f: dict(sorted(Counter(it["difficulty"]["bucket"] for it in rows if it["family"] == f).items()))
                                     for f in sorted(fam)},
            "verification_pass_rate": 1.0 if rows else None,
            "reference_reply_checked": sum(1 for it in rows if it.get("_ref_checked")),
            "majority_answer_rate": v1build._majority(rows),
            "hidden_code_cases": sum(it["verifier"].get("n_hidden", 0) for it in rows),
            "effective_diversity": {"distinct_signatures": len({it["signature"] for it in rows}),
                                    "items": len(rows), "template_inflation": round(len(rows) / max(1, len({it["signature"] for it in rows})), 2),
                                    "per_family": {f: {k: d[k] for k in ("n", "signatures", "template_inflation", "max_per_signature")}
                                                   for f, d in div.items() if f != "_total"}},
        }
        if split == "train":
            rep[split]["near_dup_clusters"] = {f: d["near_dup"] for f, d in div.items() if f != "_total"}
    rep["rejections"] = {k: v for k, v in stats.items()
                         if any(s in k for s in ("failed", "rejected", "hackable", "error", "disagrees", "passes"))}
    return rep


def card(manifest, report) -> str:
    tr, ev = report["train"], report["eval"]
    lines = [f"# {CORPUS} v{manifest['version']}", "",
             "Synthetic, programmatically verified corpus. Every item comes from a deterministic generator in this repository "
             "(`vincent/datafactory`), records its generator, seed, level and variant, and regenerates bit-identically "
             f"(audited at build). License: {LICENSE['terms']}. No model outputs, no web or third-party text.", "",
             "## Regenerate", "", f"    {manifest['regenerate']}", "",
             f"Dataset sha256 `{manifest['dataset_sha256']}`.", "",
             "## Size is reported as structural diversity, not raw count", "",
             "| split | items | distinct structural signatures | template inflation (items / signature) |", "|---|---|---|---|",
             f"| train | {tr['items']} | {tr['effective_diversity']['distinct_signatures']} | {tr['effective_diversity']['template_inflation']} |",
             f"| eval | {ev['items']} | {ev['effective_diversity']['distinct_signatures']} | {ev['effective_diversity']['template_inflation']} |", "",
             f"Train items are capped at {manifest['config']['cap']} per signature (eval {manifest['config']['eval_cap']}). "
             "A signature is (family, problem structure): for v2 families the generator's coarse structure label (task, size class, "
             "sub-variant, operation chain); for v1 families the entity-stripped prompt skeleton + answer shape "
             "(`corpus/diversity.py`).", "",
             "| family | train | signatures | eval |", "|---|---|---|---|"]
    for f in sorted(tr["by_family"]):
        d = tr["effective_diversity"]["per_family"].get(f, {})
        lines.append(f"| {f} | {tr['by_family'][f]} | {d.get('signatures', '')} | {ev['by_family'].get(f, 0)} |")
    lines += ["", "## Verification", "",
              "* v2 items: the gold answer equals an independent oracle (`v2/oracles.py`: brute force, exhaustive enumeration, "
              "sympy, float SI recomputation, independent spec functions; it imports no generator).",
              "* Every item's reply verifier accepts the reference and rejects reward-hack probes; code items run in the sandbox "
              "(reference passes visible + hidden cases, a wrong / mutated solution and a hard-coded-visible cheat fail).",
              "* Self-correction items: the flawed attempt fails the verifier; the target is the verified reference.",
              "* v1 families: v1 pipeline (N-version generator checkers + reply verifier + probes).", "",
              "## Separation", "",
              "Disjoint seed namespaces, held-out templates, a distinct eval frame, exact + MinHash dedupe, benchmark 8-gram "
              "decontamination, v2 eval items matching v1 train dropped, v2 train filtered by the v1 and v2 eval guards "
              "(`corpus/guard.py: load_all`).", "",
              "## Curricula", "", "See `curricula/` (easy_to_hard, balanced, staged sft/rft/grpo).", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--budget", type=int, default=1800)
    ap.add_argument("--eval-budget", type=int, default=140)
    ap.add_argument("--cap", type=int, default=40)
    ap.add_argument("--eval-cap", type=int, default=3)
    ap.add_argument("--patience", type=int, default=400)
    ap.add_argument("--families", nargs="*")
    a = ap.parse_args(argv)
    res = build(Path(a.out), seed=a.seed, budget=a.budget, eval_budget=a.eval_budget, cap=a.cap, eval_cap=a.eval_cap,
                patience=a.patience, families=a.families)
    print(json.dumps({"files": res["manifest"]["files"], "dataset_sha256": res["manifest"]["dataset_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
