"""Assemble ``data/gptoss/quant_v1/{train,validation,test_ood}.jsonl`` + ``manifest.json``.

Pipeline: generate per split and kind (deterministic seeds ``<seed>|<split>|<kind>``) -> chat rows -> independent
re-verification of every row (:func:`vincent.quantlab.verifier.reverify`; any failure aborts) -> cross-split dedupe
(evaluation splits win) -> trim to the requested sizes -> curriculum ordering of train -> write to a staging
directory -> contamination checks (frozen quant test / validation sets vs. every output file; internal OOD splits vs.
train) -> refuse (delete staging, raise) if any check fails -> move files into place and write the manifest.

Split mapping: generator split ``train`` -> ``train``, ``validation`` -> ``validation``, ``test`` -> ``test_ood``.
``test_ood`` uses held-out templates and instruction phrasings, held-out parameter bands / extrapolated integer
ranges, held-out ticker symbols, and whole held-out sub-families (``holdout`` variants) that never appear in train.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .abstain import GENS, abstention
from .base import SPLIT_NAMES, VERSION, Item
from .dedupe import (dedupe_splits, eval_side_clean, frozen_contamination, internal_leakage, require_clean,
                     summarize)
from .families import FAMILIES
from .infra import GENERATORS, curriculum_order
from .verifier import item_from_row, reverify

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "gptoss" / "quant_v1"
SYSTEM = ("You are a careful quantitative trading analyst. Follow the stated conventions, show concise working and end "
          "with one line `ANSWER: <value>`; answer `ANSWER: INSUFFICIENT` if no unique answer exists.")
DISCLAIMER = ("Accuracy on these synthetic calculation tasks measures arithmetic/convention correctness only; it is "
              "NOT evidence of trading profitability or of a tradable edge.")
ROW_META_DROP = ("signature", "source", "band_params")    # recorded once per variant in the manifest


@dataclass
class BuildConfig:
    n_train: int = 6000
    n_validation: int = 600
    n_test_ood: int = 1000
    seed: int = 20261210
    mix: Dict[str, float] = field(default_factory=lambda: {"base": 0.60, "counterfactual": 0.08, "error_detect": 0.07,
                                                           "self_correct": 0.07, "abstain": 0.07, "adversarial": 0.11})
    hint_rate: float = 0.15            # share of computable base items that also carry the abstention hint
    holdout_boost: float = 0.25        # test_ood: chance to force a held-out sub-family when the family has one
    overgen: float = 0.08              # extra generation to absorb dedupe drops
    order: str = "curriculum"          # or "shuffle"
    check_frozen: bool = True


def _row(item: Item, out_split: str) -> Dict[str, Any]:
    meta = {k: v for k, v in item.meta.items() if k not in ROW_META_DROP}
    if meta.get("hard_negatives"):
        meta["hard_negatives"] = [{"answer": n["answer"], "error_type": n["error_type"]} for n in meta["hard_negatives"]]
    meta.update({"id": item.id, "family": item.family, "split": out_split, "gen_split": item.split,
                 "answer": item.answer, "answer_kind": item.answer_kind, "tolerance": item.tolerance})
    if out_split == "test_ood":
        axes = ["template", "instruction", "param_region", "symbols"]
        if meta.get("holdout_variant"):
            axes.append("variant")
        meta["ood_axes"] = axes
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item.prompt},
                         {"role": "assistant", "content": item.reference}], "meta": meta}


def _quotas(n: int, mix: Dict[str, float]) -> Dict[str, int]:
    tot = sum(mix.values())
    q = {k: int(round(n * v / tot)) for k, v in mix.items()}
    q["base"] += n - sum(q.values())
    return q


def generate_split(gen_split: str, n: int, cfg: BuildConfig) -> List[Item]:
    out: List[Item] = []
    fams = sorted(FAMILIES)
    for kind, k in _quotas(n, cfg.mix).items():
        rng = random.Random(f"{cfg.seed}|{gen_split}|{kind}")
        got, tries = 0, 0
        while got < k:
            tries += 1
            if tries > 20 * k + 100:
                raise RuntimeError(f"could not generate {k} {kind} items for {gen_split}")
            if kind == "abstain":
                out.append(abstention(rng.choice(sorted(GENS)), rng, gen_split))
                got += 1
                continue
            fam = FAMILIES[fams[(got + tries) % len(fams)]]
            variant = None
            hold = [v.name for v in fam.variants if v.holdout]
            if gen_split == "test" and hold and rng.random() < cfg.holdout_boost:
                variant = rng.choice(hold)
            if kind == "base":
                it = GENERATORS["base"](fam, rng, gen_split, variant, hint=rng.random() < cfg.hint_rate)
            else:
                it = GENERATORS[kind](fam, rng, gen_split, variant)
            if it is None:
                continue
            out.append(it)
            got += 1
    return out


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def _trim(rows: List[Dict[str, Any]], n: int, seed: int, split: str) -> List[Dict[str, Any]]:
    """Keep ``n`` rows, preserving the kind mix proportionally (deterministic)."""
    if len(rows) <= n:
        return rows
    rng = random.Random(f"{seed}|trim|{split}")
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_kind.setdefault(r["meta"]["kind"], []).append(r)
    keep: List[Dict[str, Any]] = []
    for kind, rs in sorted(by_kind.items()):
        rs = list(rs)
        rng.shuffle(rs)
        keep += rs[:int(n * len(rs) / len(rows))]
    ids = {r["meta"]["id"] for r in keep}
    keep += [r for r in rows if r["meta"]["id"] not in ids][:n - len(keep)]
    return keep


def stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    m = [r["meta"] for r in rows]
    return {"n": len(rows), "family": dict(sorted(Counter(x["family"] for x in m).items())),
            "difficulty": dict(sorted(Counter(str(x["difficulty"]) for x in m).items())),
            "kind": dict(sorted(Counter(x["kind"] for x in m).items())),
            "answer_kind": dict(sorted(Counter(x["answer_kind"] for x in m).items())),
            "holdout_variant_rows": sum(1 for x in m if x.get("holdout_variant")),
            "variants": len({x["variant"] for x in m}),
            "abstain_hint_rows": sum(1 for x in m if x.get("abstain_hint")),
            "with_hard_negatives": sum(1 for x in m if x.get("hard_negatives"))}


def build(out_dir: Path = DEFAULT_OUT, cfg: Optional[BuildConfig] = None,
          extra_rows: Optional[Dict[str, List[Dict[str, Any]]]] = None, log=print) -> Dict[str, Any]:
    """Build the corpus. ``extra_rows`` (split -> chat rows) are appended before dedupe/contamination; they are
    checked like generated rows (used for curated additions and for testing the contamination refusal)."""
    cfg = cfg or BuildConfig()
    t0 = time.time()
    want = {"train": cfg.n_train, "validation": cfg.n_validation, "test": cfg.n_test_ood}
    splits: Dict[str, List[Dict[str, Any]]] = {}
    reverified, failures = Counter(), []
    for gs, n in want.items():
        name = SPLIT_NAMES[gs]
        items = generate_split(gs, int(n * (1 + cfg.overgen)) + 5, cfg)
        rows = [_row(it, name) for it in items]
        for r in rows:
            ok, why = reverify(item_from_row(r))
            reverified[name] += 1
            if not ok:
                failures.append((r["meta"]["id"], why))
        splits[name] = rows
        log(f"[quantlab] {name}: generated {len(rows)} rows ({time.time() - t0:.1f}s)")
    if failures:
        raise AssertionError(f"{len(failures)} rows failed independent re-verification, e.g. {failures[:5]}")
    for s, rs in (extra_rows or {}).items():
        splits.setdefault(s, []).extend(rs)
    deduped, dd_stats = dedupe_splits(splits)
    extra_ids = {r["meta"]["id"] for rs in (extra_rows or {}).values() for r in rs}
    target = {"train": cfg.n_train, "validation": cfg.n_validation, "test_ood": cfg.n_test_ood}
    final = {}
    for s in ("train", "validation", "test_ood"):
        gen = [r for r in deduped[s] if r["meta"]["id"] not in extra_ids]
        final[s] = _trim(gen, target[s], cfg.seed, s) + [r for r in deduped[s] if r["meta"]["id"] in extra_ids]
    if cfg.order == "curriculum":
        final["train"] = curriculum_order(final["train"], cfg.seed)
    else:
        random.Random(f"{cfg.seed}|shuffle").shuffle(final["train"])
    for s in ("validation", "test_ood"):
        final[s] = sorted(final[s], key=lambda r: r["meta"]["id"])

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = out_dir.parent / f".{out_dir.name}.staging-{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        for s, rs in final.items():
            _write_jsonl(stage / f"{s}.jsonl", rs)
        frozen = {}
        if cfg.check_frozen:
            for k, r in frozen_contamination([stage / "train.jsonl"]).items():
                frozen[f"{k}|train"] = r
            for k, r in frozen_contamination([stage / "validation.jsonl", stage / "test_ood.jsonl"]).items():
                frozen[f"{k}|validation+test_ood"] = eval_side_clean(r)
        internal = internal_leakage({"validation": final["validation"], "test_ood": final["test_ood"]}, stage / "train.jsonl")
        log(f"[quantlab] contamination: frozen {[(k, r['passed']) for k, r in frozen.items()]}, "
            f"internal {[(k, r['passed']) for k, r in internal.items()]}")
        require_clean({**{f"frozen:{k}": v for k, v in frozen.items()}, **{f"internal:{k}": v for k, v in internal.items()}})
        out_dir.mkdir(parents=True, exist_ok=True)
        man_files = {}
        for s in final:
            dst = out_dir / f"{s}.jsonl"
            os.replace(stage / f"{s}.jsonl", dst)
            man_files[s] = {"path": f"{s}.jsonl", "rows": len(final[s]), "sha256": _sha(dst), "bytes": dst.stat().st_size}
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    fam_info = {f.name: {"description": f.description, "variants": [{"name": v.name, "holdout": v.holdout,
                                                                    "templates": len(v.templates), "alt_kind": v.alt_kind,
                                                                     "band_params": {k: list(b) for k, b in v.band_params().items()},
                                                                     "cf_keys": list(v.cf_keys)}
                                                                   for v in f.variants]} for f in FAMILIES.values()}
    man = {"schema": "vincent.quantlab.corpus/v1", "generator_version": VERSION, "created": time.time(),
           "source": {"kind": "synthetic", "generator": "vincent.quantlab", "version": VERSION},
           "config": asdict(cfg), "system_prompt": SYSTEM, "disclaimer": DISCLAIMER,
           "row_format": "chat: {messages: [system, user, assistant(working + ANSWER line)], meta: {...}}",
           "files": man_files, "splits": {s: stats(rs) for s, rs in final.items()},
           "reverification": {"rows_checked": dict(reverified), "failures": len(failures),
                              "method": "decode meta.params, recompute with the independent solver, compare with the stored answer within tolerance; kind-specific checks"},
           "dedupe": dd_stats,
           "contamination": {"frozen": {k: dict(summarize(v), **({"note": v["note"]} if "note" in v else {})) for k, v in frozen.items()},
                             "internal_ood": {k: summarize(v) for k, v in internal.items()},
                             "frozen_checked": bool(cfg.check_frozen)},
           "families": fam_info, "abstention_generators": sorted(GENS), "build_seconds": round(time.time() - t0, 1)}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    log(f"[quantlab] wrote {out_dir} in {time.time() - t0:.1f}s")
    return man


__all__ = ["BuildConfig", "DEFAULT_OUT", "DISCLAIMER", "SYSTEM", "build", "generate_split", "stats"]
