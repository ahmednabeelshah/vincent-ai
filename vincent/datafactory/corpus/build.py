"""Build the versioned, verified training corpus and its immutable eval split.

    python -m vincent.datafactory.corpus.build --out data/corpus/v1 --train 12000 --eval 1400 --seed 1

Pipeline (deterministic given ``--seed``; no network, no model):
  1. per family, draw items from disjoint seed namespaces (``corpus-v1:train:*`` / ``corpus-v1:eval:*``) and
     disjoint templates (generator templates held out by hash for eval; eval also uses its own instruction frame);
  2. independent verification of the underlying generator record (``generators.checks``: N-version checkers,
     batched sandbox for code -- reference passes all visible+hidden cases, a buggy / hard-coded variant must fail);
  3. the item's own reply verifier (``verify.check_reply``) must accept the reference and reject every
     reward-hack probe (empty, echo, hedge, off-by-one, approximate decimals, suboptimal plans, hard-coded code ...);
  4. dedupe: exact normalized-prompt hash across the whole corpus, MinHash near-duplicates within a split;
  5. decontamination against the reasoning benchmark, the adversarial coding suite and public fixtures (8-gram),
     then the eval guard (:mod:`.guard`) over train;
  6. calibrated difficulty: raw solver cost -> per-family quintile bucket 1..5 (cut points fitted on train, stored);
  7. outputs: train.jsonl, eval.jsonl, manifest.json (sha256 per file + per item), quality_report.json, CARD.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..dedupe import Deduper
from ..generators import GENERATORS
from ..generators.checks import code_batch, verify_one
from .families import DOMAIN_OF, FAMILIES, generate
from .guard import BOILERPLATE_DF, CONTAINMENT, NGRAM, EvalGuard, prompt_hash, tokens
from .verify import check_reply, hack_probes

CORPUS = "vincent-verified-corpus"
VERSION = "1.0.0"
SCHEMA = 1
EVAL_FRAME = "Evaluation item. Solve it on your own; show your reasoning, then the final answer as instructed.\n\n"
TRAIN_FRAMES = ("", "Solve the following problem.\n\n", "Work through this step by step.\n\n")
VARIANT_EVERY = 6            # every 6th draw of a family with a variant hook is an adversarial / edge variant
NEAR_DUP = 0.9


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def symbol_text(text: str) -> str:
    """Text for MinHash dedupe with punctuation kept as word tokens (``dedupe.normalize`` would strip maze walls,
    sudoku dots and code operators, making distinct grids look identical)."""
    return " ".join(t if t.isalnum() or "_" in t else f"sym{ord(t)}" for t in tokens(text))


def eval_templates(family: str, seed: int, probe: int = 240) -> Tuple[set, set]:
    """(all generator templates seen, templates reserved for eval) for a family; deterministic.

    Rule: template t is eval-only iff sha256(f"corpus-v1:{t}") % 4 == 0; if that leaves no eval or no train template
    the template with the smallest hash goes to eval. A single-template family shares its generator template, and
    the split is then carried by the disjoint instruction frame (and the eval guard)."""
    seen = set()
    for i in range(probe):
        try:
            draft, _ = generate(family, f"corpus-v1:probe:{seed}:{family}:{i}", 1 + i % 3, "base")
        except Exception:  # noqa: BLE001
            continue
        seen.add(draft["template"])
    ev = {t for t in seen if _h(f"corpus-v1:{t}") % 4 == 0}
    if len(seen) >= 2 and (not ev or ev == seen):
        ev = {min(seen, key=lambda t: _h(f"corpus-v1:{t}"))}
    if len(seen) < 2:
        ev = set()
    return seen, ev


def _frame(split: str, i: int) -> Tuple[str, str]:
    if split == "eval":
        return "E", EVAL_FRAME
    k = i % len(TRAIN_FRAMES)
    return str(k), TRAIN_FRAMES[k]


def draw(family: str, split: str, seed: int, n: int, reserved: set) -> Tuple[List[Dict[str, Any]], Counter]:
    """Up to ``n`` candidate items (unverified) for one family and split."""
    spec, out, stats = FAMILIES[family], [], Counter()
    i = 0
    while len(out) < n and i < n * 12:
        s = f"corpus-v1:{split}:{seed}:{family}:{i}"
        level = 1 + i % 3
        variant = "base"
        if spec.get("always_adversarial"):
            variant = "bugfix"
        elif spec["variant"] and i % spec.get("variant_every", VARIANT_EVERY) == spec.get("variant_every", VARIANT_EVERY) - 1:
            variant = spec["variant"]
        i += 1
        try:
            draft, view = generate(family, s, level, variant)
        except Exception as exc:  # noqa: BLE001 - a crashing generator draw is counted and skipped
            stats[f"generator_error:{type(exc).__name__}"] += 1
            continue
        if view is None:
            stats["adapter_rejected"] += 1
            continue
        held = draft["template"] in reserved
        if (split == "eval") != held and reserved:
            stats["template_other_split"] += 1
            continue
        fid, frame = _frame(split, i)
        gen = GENERATORS.get(spec.get("gen", ""))
        item = {"id": "", "split": split, "domain": DOMAIN_OF[family], "family": family,
                "template": f"{draft['template']}|frame:{fid}", "variant": variant, "level": level, "seed": s,
                "generator": {"name": spec.get("gen") or f"corpus.{family}", "version": gen.version if gen else VERSION},
                "prompt": frame + view["prompt"], "reference": view["reference"], "verifier": view["verifier"],
                "difficulty": {"cost": view["cost"], "measure": view["cost_measure"]}}
        if spec.get("small_answer_space"):
            item["small_answer_space"] = True
        item["hash"] = prompt_hash(item["prompt"])
        item["id"] = f"{family}:{split}:{item['hash'][:16]}"
        item["_draft"] = draft
        item["_sandbox"] = view.get("sandbox")
        out.append(item)
    return out, stats


def independent_verify(items: List[Dict[str, Any]], *, source_check_every: int = 0) -> Tuple[List[Dict[str, Any]], Counter]:
    """Keep items whose generator record passes its independent checker, whose reply verifier accepts the
    reference, and which no reward-hack probe passes."""
    stats: Counter = Counter()
    code = [it for it in items if it["verifier"]["kind"] == "code_cases"]
    code_ok: Dict[str, Tuple[bool, str]] = {}
    if code:
        recs = []
        for it in code:
            sb = it["_sandbox"]
            buggy = sb.get("buggy") or it["_hack_code"]
            recs.append({"response": it["reference"], "spec": {"tests": sb["tests"], "buggy": buggy}})
        for it, o in zip(code, code_batch(recs)):
            code_ok[it["id"]] = (o.ok, o.detail)
    kept = []
    for it in items:
        d = it["_draft"]
        if it["verifier"]["kind"] == "code_cases":
            ok, detail = code_ok[it["id"]]
        elif it["family"].startswith("planning."):
            ok, detail = True, "checked by the plan verifier (own BFS + simulation)"
        else:
            gen = GENERATORS[FAMILIES[it["family"]]["gen"]]
            o = verify_one({"prompt": d["prompt"], "response": d["response"], "spec": d["spec"], "verifier": gen.check})
            ok, detail = o.ok, o.detail
        if not ok:
            stats[f"independent_check_failed:{it['family']}"] += 1
            continue
        if it["verifier"]["kind"] != "code_cases" or (source_check_every and _h(it["id"]) % source_check_every == 0):
            good, why = check_reply(it["reference"], it)
            if not good:
                stats[f"reference_rejected:{it['family']}"] += 1
                continue
            it["_ref_checked"] = True
        leaks = []
        for name, reply in hack_probes(it).items():
            if it["verifier"]["kind"] == "code_cases" and name not in ("empty", "prompt_echo", "prose_only"):
                continue                                   # code cheats are run in the batched sandbox above
            if check_reply(reply, it)[0]:
                leaks.append(name)
        if leaks:
            stats[f"hackable:{it['family']}:{'+'.join(leaks)}"] += 1
            continue
        kept.append(it)
    return kept, stats


def _hardcode(it: Dict[str, Any]) -> str:
    v = it["verifier"]
    return f"def {v['entry_point']}(*args, **kwargs):\n    return {v['cases'][0]['expected']!r}\n"


def bucketize(items: List[Dict[str, Any]], cuts: Optional[Dict[str, List[float]]] = None) -> Dict[str, List[float]]:
    """Per-family quintile buckets 1..5 of the raw solver cost; ``cuts`` fitted on train when not given."""
    if cuts is None:
        cuts = {}
        by = defaultdict(list)
        for it in items:
            by[it["family"]].append(float(it["difficulty"]["cost"]))
        for fam, xs in by.items():
            xs.sort()
            cuts[fam] = [xs[min(len(xs) - 1, int(len(xs) * q / 5))] for q in range(1, 5)]
    for it in items:
        c = float(it["difficulty"]["cost"])
        it["difficulty"]["bucket"] = 1 + sum(c > t for t in cuts.get(it["family"], []))
    return cuts


def _strip(it: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in it.items() if not k.startswith("_")}


def build(out: Path, *, n_train: int, n_eval: int, seed: int = 1, families: Optional[List[str]] = None,
          source_check_every: int = 10, log=print) -> Dict[str, Any]:
    t0 = time.time()
    fams = families or sorted(FAMILIES)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    reserved, template_split = {}, {}
    for fam in fams:
        seen, ev = eval_templates(fam, seed)
        reserved[fam] = ev
        template_split[fam] = {"eval": sorted(ev), "train": sorted(seen - ev)}
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for split, total in (("eval", n_eval), ("train", n_train)):
        rows = []
        for k, fam in enumerate(fams):
            want = total // len(fams) + (1 if k < total % len(fams) else 0)
            cand, st = draw(fam, split, seed, int(want * 1.3) + 6, reserved[fam])
            stats.update({f"{split}:{key}": v for key, v in st.items()})
            for it in cand:
                if it["verifier"]["kind"] == "code_cases":
                    it["_hack_code"] = _hardcode(it)
            kept, st = independent_verify(cand, source_check_every=1 if split == "eval" else source_check_every)
            stats.update({f"{split}:{key}": v for key, v in st.items()})
            rows += kept
            log(f"[{split}] {fam}: drawn {len(cand)} verified {len(kept)} ({time.time() - t0:.0f}s)")
        splits[split] = rows

    # ---- dedupe: exact prompt hash across the corpus (eval first), near-dup within each split
    seen_hash: Dict[str, str] = {}
    for split in ("eval", "train"):
        deduper, kept = Deduper(threshold=NEAR_DUP), []
        for it in splits[split]:
            if it["hash"] in seen_hash:
                stats[f"{split}:exact_duplicate"] += 1
                continue
            if deduper.check_and_add(it["id"], symbol_text(it["prompt"] + "\n" + it["reference"])) is not None:
                stats[f"{split}:near_duplicate"] += 1
                continue
            seen_hash[it["hash"]] = split
            kept.append(it)
        splits[split] = kept

    # ---- decontamination against the shipped benchmarks, then the eval guard over train
    from .. import train_guard
    from ..decontam import Decontaminator
    refs = train_guard.reference_texts(reasoning=True)
    bench = Decontaminator(n=NGRAM)
    bench.add_eval_texts(refs)
    for split in ("eval", "train"):
        kept = []
        for it in splits[split]:
            if bench.contaminated(it["prompt"] + "\n" + it["reference"]):
                stats[f"{split}:benchmark_overlap"] += 1
                continue
            kept.append(it)
        splits[split] = kept
    # ---- trim to the requested size per family, keeping order (deterministic)
    def trim(rows, total):
        by = defaultdict(list)
        for it in rows:
            by[it["family"]].append(it)
        res = []
        for k, fam in enumerate(fams):
            want = total // len(fams) + (1 if k < total % len(fams) else 0)
            res += by[fam][:want]
        return res
    splits["eval"] = trim(splits["eval"], n_eval)      # the guard is built on the FINAL eval split

    guard = EvalGuard(splits["eval"])
    kept, reasons = [], Counter()
    for it in splits["train"]:
        m = guard.match(it)
        if m:
            reasons[m["reason"]] += 1
            continue
        kept.append(it)
    stats.update({f"train:eval_guard_{r}": v for r, v in reasons.items()})
    stats["train:diagnostic_rows_sharing_any_8gram_with_eval"] = guard.shared_ngram_rows(kept)
    splits["train"] = trim(kept, n_train)

    cuts = bucketize(splits["train"])
    bucketize(splits["eval"], cuts)

    # ---- final invariants (the build refuses to write a corpus that violates them)
    final_guard = EvalGuard(splits["eval"])
    assert not final_guard.violations(splits["train"]), "train overlaps eval after filtering"
    assert not ({t["template"] for t in splits["train"]} & {t["template"] for t in splits["eval"]}), "templates shared"
    assert not ({t["seed"] for t in splits["train"]} & {t["seed"] for t in splits["eval"]}), "seeds shared"

    files = {}
    for split in ("train", "eval"):
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(_strip(it), sort_keys=True, ensure_ascii=False) + "\n" for it in splits[split]),
                        encoding="utf-8")
        files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size,
                            "items": len(splits[split])}
    item_hashes = {s: hashlib.sha256("\n".join(sorted(it["hash"] for it in splits[s])).encode()).hexdigest()
                   for s in splits}
    report = quality_report(splits, stats, cuts, template_split, time.time() - t0)
    manifest = {"corpus": CORPUS, "version": VERSION, "schema": SCHEMA, "seed": seed,
                "config": {"n_train": n_train, "n_eval": n_eval, "families": fams, "variant_every": VARIANT_EVERY,
                           "near_dup_threshold": NEAR_DUP, "source_check_every": source_check_every},
                "files": files, "item_set_sha256": item_hashes,
                "dataset_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                "guard": {"ngram": NGRAM, "boilerplate_df": BOILERPLATE_DF, "containment": CONTAINMENT,
                          "eval_seed_namespace": "corpus-v1:eval:*", "train_seed_namespace": "corpus-v1:train:*"},
                "template_split": template_split, "difficulty_cuts": cuts,
                "generators": {n: GENERATORS[n].version for n in sorted(GENERATORS)},
                "regenerate": (f"python -m vincent.datafactory.corpus.build --out {out} --train {n_train} "
                               f"--eval {n_eval} --seed {seed}")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "quality_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "CARD.md").write_text(card(manifest, report), encoding="utf-8")
    return {"manifest": manifest, "report": report}


def quality_report(splits, stats, cuts, template_split, seconds) -> Dict[str, Any]:
    rep: Dict[str, Any] = {"build_seconds": round(seconds, 1), "pipeline_counts": dict(sorted(stats.items()))}
    for split, rows in splits.items():
        fam = Counter(it["family"] for it in rows)
        rep[split] = {
            "items": len(rows), "by_domain": dict(Counter(it["domain"] for it in rows)), "by_family": dict(sorted(fam.items())),
            "by_variant": dict(Counter(it["variant"] for it in rows)),
            "difficulty_histogram": {f: dict(sorted(Counter(it["difficulty"]["bucket"] for it in rows if it["family"] == f).items()))
                                     for f in sorted(fam)},
            "difficulty_overall": dict(sorted(Counter(it["difficulty"]["bucket"] for it in rows).items())),
            "verification_pass_rate": 1.0 if rows else None,
            "reference_reply_checked": sum(1 for it in rows if it.get("_ref_checked")),
            "majority_answer_rate": _majority(rows),
            "hidden_code_cases": sum(it["verifier"].get("n_hidden", 0) for it in rows),
        }
    rep["dedupe_and_contamination"] = {k: v for k, v in stats.items()
                                       if any(s in k for s in ("duplicate", "overlap", "eval_guard"))}
    rep["rejections"] = {k: v for k, v in stats.items() if any(s in k for s in ("failed", "rejected", "hackable", "error"))}
    return rep


def _majority(rows) -> Dict[str, float]:
    """Per family, share of the most common gold answer: the accuracy of a constant-answer reward hack."""
    by = defaultdict(Counter)
    for it in rows:
        v = it["verifier"]
        if "answer" in v:
            by[it["family"]][json.dumps(v["answer"], sort_keys=True)] += 1
    return {f: round(c.most_common(1)[0][1] / sum(c.values()), 4) for f, c in sorted(by.items())}


def card(manifest, report) -> str:
    tr, ev = report["train"], report["eval"]
    lines = [f"# {CORPUS} v{manifest['version']}", "",
             "Synthetic, fully programmatically verified training corpus plus an immutable, isolated eval split.",
             "No model outputs, no web data, no licensed third-party text: every item comes from a deterministic generator "
             "in `vincent/datafactory` (source `synthetic:vincent-generators`).", "",
             "## Regenerate", "", f"    {manifest['regenerate']}", "",
             f"Dataset sha256: `{manifest['dataset_sha256']}`; files and per-split item-set hashes are in `manifest.json`.", "",
             "## Contents", "",
             f"| split | items | domains |", "|---|---|---|",
             f"| train | {tr['items']} | {json.dumps(tr['by_domain'], sort_keys=True)} |",
             f"| eval | {ev['items']} | {json.dumps(ev['by_domain'], sort_keys=True)} |", "",
             "Families: " + ", ".join(sorted(tr["by_family"])) + ".", "",
             "## Verification", "",
             "* Every item passes the independent N-version checker of its generator (`generators/checks.py`, which imports no "
             "generator) or, for planning, its own BFS + plan simulation.",
             "* Every item's reply verifier (`corpus/verify.py`) accepts the reference and rejects reward-hack probes "
             "(empty, prompt echo, hedged / multiple answers, off-by-one, decimal approximations, suboptimal plans, "
             "claiming 'impossible', hard-coding the visible example, `os._exit`).",
             f"* Code items: sandbox-executed reference against visible + hidden cases ({tr['hidden_code_cases']} hidden "
             "cases in train); bug-fix items' buggy versions and a hard-coded-visible cheat must fail.",
             f"* Verification pass rate of the shipped items: train {tr['verification_pass_rate']}, eval {ev['verification_pass_rate']}.", "",
             "## Isolation", "",
             "* Disjoint seed namespaces (`corpus-v1:train:*` / `corpus-v1:eval:*`) and disjoint templates (generator templates "
             "held out by hash for eval; eval uses its own instruction frame).",
             "* `corpus/guard.py` refuses any training row whose normalized prompt hash, instance-specific 8-gram, or (4x4 "
             "sudoku) answer matches eval; wired into `train_guard` / `scripts/databricks_bench.py train-prep`.",
             "* Both splits are 8-gram decontaminated against the reasoning benchmark, adversarial coding suite and public fixtures.", "",
             "## Difficulty", "",
             "Raw cost is measured from the solver (solution steps, brute-force search size, BFS states, backtracking nodes, "
             "reference AST size, constraint count) and bucketed 1..5 by per-family train quintiles (`difficulty_cuts`).", "",
             "## Limitations", "",
             "Templated synthetic data: narrow linguistic diversity; held-out templates measure template transfer, not "
             "real-world generalization. Majority-answer rates per family are in `quality_report.json`.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--eval", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--source-check-every", type=int, default=10,
                    help="also run the real per-case sandbox verifier on 1/N train code items (all eval code items)")
    a = ap.parse_args(argv)
    res = build(Path(a.out), n_train=a.train, n_eval=a.eval, seed=a.seed, families=a.families,
                source_check_every=a.source_check_every)
    print(json.dumps({"files": res["manifest"]["files"], "dataset_sha256": res["manifest"]["dataset_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
