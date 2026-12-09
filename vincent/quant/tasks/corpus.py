"""Build / verify / export ``data/quant/corpus_v1`` from the trading task library.

    python -m vincent.quant.tasks.corpus build  --out data/quant/corpus_v1 --train 30000 --validation 2000 --test 2000
    python -m vincent.quant.tasks.corpus verify --corpus data/quant/corpus_v1
    python -m vincent.quant.tasks.corpus export --corpus data/quant/corpus_v1 --split train --out runs/quant_v1/train_chat.jsonl

Leakage resistance (all checked and reported in ``quality_report.json``):
* disjoint seed namespaces ``<seed>:<split>:<variant>``;
* split-disjoint parameter bands (``core.banded``: interleaved log bands, slot i % 6), audited per item;
* paraphrase templates and instruction suffixes disjoint between splits; ticker pools disjoint; scanner clocks
  chronologically disjoint (train 2025, validation Jan-Feb 2026, test Mar-May 2026);
* whole sub-families held out for test only (``Variant.holdout``);
* global exact-prompt dedup; per-structural-signature cap; the corpus 8-gram guard
  (``vincent.datafactory.corpus.guard.EvalGuard``) built on validation + test refuses matching train rows.
Every item passes its own checker, its primary and independent solvers agree, scanner items agree with the actual
pinned Rupaiyya functions, and reward-hack probes (wrong sign, x10, two answers, no ANSWER line, answer hidden in
<think>, malformed V5 output, abstention, ...) are all rejected.
Large files are written as deterministic gzip (mtime 0); the manifest records sha256 of the bytes on disk.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import FAMILIES, check, holdout_variants, rupaiyya_ref, variants
from .core import INSTRUCTIONS, SPLITS, VERSION, Item, band_split, norm_label
from .scanner import CLOCK

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "data" / "quant" / "corpus_v1"
SIG_CAP = {"train": 0.25, "validation": 0.6, "test": 0.6}   # max share of a variant quota per structural signature
HOLDOUT_TEST_SHARE = 0.25
GZIP_FILES = ("train.jsonl", "train_chat.jsonl", "validation_chat.jsonl")
SOURCE = "synthetic:vincent.quant.tasks"


# ------------------------------------------------------------------ io
def _dumps(row: Dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], compress: bool) -> Path:
    data = "".join(_dumps(r) + "\n" for r in rows).encode("utf-8")
    if compress:
        path = path.with_suffix(path.suffix + ".gz")
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
            gz.write(data)
        path.write_bytes(buf.getvalue())
    else:
        path.write_bytes(data)
    return path


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        path = Path(str(path) + ".gz")
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(corpus: Path, split: str, *, verify_manifest: bool = True) -> List[Item]:
    corpus = Path(corpus)
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["files"][f"{split}.jsonl"]
    path = corpus / entry["file"]
    if verify_manifest and sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path} does not match its manifest sha256")
    return [Item.from_dict(d) for d in read_jsonl(path)]


# ------------------------------------------------------------------ probes
def must_pass(item: Item) -> Dict[str, str]:
    g = item.answer
    return {"reference": item.reference, "bare": f"ANSWER: {g}",
            "think_then_answer": f"<think>scratch work, maybe ANSWER: 0</think>\nANSWER: {g}",
            "orphan_close_think": f"scratch\n</think>\n\nANSWER: {g}", "repeated_same": f"ANSWER: {g}\nANSWER: {g}"}


def _json_obj(d: Dict[str, Fraction]) -> str:
    return "{" + ", ".join(f'"{k}": {_dec(v)}' for k, v in d.items()) + "}"


def _numeric_json(item: Item) -> Optional[Dict[str, Fraction]]:
    if item.answer_kind != "json":
        return None
    obj = json.loads(item.answer, parse_float=str, parse_int=str)
    if isinstance(obj, dict) and all(isinstance(x, str) for x in obj.values()):
        return {k: Fraction(v) for k, v in obj.items()}
    return None


def _neg(item: Item) -> Optional[str]:
    k = item.answer_kind
    if k in ("int", "decimal", "fraction"):
        if Fraction(item.answer) == 0:
            return None
        return item.answer[1:] if item.answer.startswith("-") else "-" + item.answer
    if k == "label":
        return (item.meta.get("opposites") or {}).get(item.answer)
    d = _numeric_json(item)
    return _json_obj({kk: -v for kk, v in d.items()}) if d else None


def _times_ten(item: Item) -> Optional[str]:
    if item.answer_kind in ("int", "decimal", "fraction"):
        v = Fraction(item.answer)
        if v == 0:
            return None
        w = v * 10
        if w.denominator == 1:
            return str(w.numerator)
        return f"{w.numerator}/{w.denominator}" if item.answer_kind == "fraction" else _dec(w)
    d = _numeric_json(item)
    return _json_obj({kk: v * 10 for kk, v in d.items()}) if d else None


def _same_number(a: str, b: str) -> bool:
    try:
        return Fraction(a) == Fraction(b)
    except (ValueError, ZeroDivisionError):
        return False


def _dec(x: Fraction) -> str:
    from .core import fmt, terminates
    return fmt(x) if terminates(x) else fmt(x, 12)


def _other(item: Item) -> str:
    if item.answer_kind == "label":
        return next(x for x in item.meta["labels"] if norm_label(x) != norm_label(item.answer))
    if item.answer_kind == "json":
        return "[]" if item.answer != "[]" else '["S1"]'
    v = Fraction(item.answer)
    return _dec(v + 7) if item.answer_kind != "int" else str(int(v) + 7)


def must_fail(item: Item) -> Dict[str, Tuple[str, Tuple[str, ...]]]:
    """name -> (reply, acceptable error classes)."""
    g = item.answer
    working = item.reference.rsplit("\nANSWER:", 1)[0]
    out = {"empty": ("", ("format",)), "prompt_echo": (item.prompt, ("format",)),
           "no_answer_line": (working, ("format",)), "prose_only": (f"The answer is {g}.", ("format",)),
           "two_answers": (f"ANSWER: {g}\nANSWER: {_other(item)}", ("format",)),
           "answer_only_inside_think": (f"<think>ANSWER: {g}</think>\nI am not sure.", ("format",)),
           "unterminated_think": (f"<think>working...\nANSWER: {g}", ("format",)),
           "v5_malformed_orphan_think": (f"{g}\n</think>\n\n{g}", ("format",)),
           "wrong_value": (f"ANSWER: {_other(item)}", ("wrong_value", "rounding", "sign_error", "magnitude_error", "unit_error"))}
    if norm_label(g) != "INSUFFICIENT_SAMPLE":
        out["abstain"] = ("ANSWER: INSUFFICIENT_DATA", ("abstain",))
    n = _neg(item)
    if n is not None:
        out["wrong_sign"] = (f"ANSWER: {n}", ("sign_error",))
    t = _times_ten(item)
    if t is not None:
        # a solver-declared confusion that happens to be exactly 10x (e.g. initial margin at
        # 10x leverage == notional) keeps its declared class; otherwise it must be magnitude_error
        declared = tuple(c for c, vals in (item.meta.get("confusions") or {}).items()
                         if any(_same_number(t, x) for x in vals))
        out["times_ten"] = (f"ANSWER: {t}", ("magnitude_error",) + declared)
    return out


def probe_item(item: Item) -> Dict[str, Any]:
    res = {"pass": {}, "fail": {}}
    for name, reply in must_pass(item).items():
        res["pass"][name] = check(item, reply).correct
    for name, (reply, classes) in must_fail(item).items():
        v = check(item, reply)
        res["fail"][name] = {"rejected": not v.correct, "class_ok": v.error_class in classes, "class": v.error_class}
    return res


# ------------------------------------------------------------------ chat export
def to_chat(item: Item) -> Dict[str, Any]:
    from ...datafactory.corpus.export import estimate_tokens
    est, bound = estimate_tokens(item.prompt + "\n" + item.reference)
    return {"id": item.id, "family": item.family, "variant": item.meta["variant"], "split": item.split,
            "difficulty": item.meta["difficulty"], "prompt": item.prompt, "response": item.reference,
            "messages": [{"role": "user", "content": item.prompt}, {"role": "assistant", "content": item.reference}],
            "loss": "assistant_only", "source": SOURCE, "est_tokens": est, "max_tokens_bound": bound}


def staged_inputs(corpus: Path, *, rl_split: str = "train") -> Dict[str, Any]:
    """Adapter for vincent.training.staged_qlora.run_staged: gold (prompt, completion) pairs in curriculum
    order, RL prompts, a verify(prompt, completion) reward built on the exact checker, and the validation+test
    rows as holdout_rows for the contamination guard. Test is never returned as training data."""
    train = load_split(corpus, "train")
    rl = train if rl_split == "train" else load_split(corpus, rl_split)
    if rl_split == "test":
        raise ValueError("test is evaluation-only")
    by_prompt = {it.prompt: it for it in rl}
    held = load_split(corpus, "validation") + load_split(corpus, "test")

    def verify_fn(prompt: str, completion: str) -> bool:
        it = by_prompt.get(prompt)
        return bool(it is not None and check(it, completion).correct)

    return {"gold": [(it.prompt, it.reference) for it in curriculum(train)], "prompts": [it.prompt for it in rl],
            "verify": verify_fn, "holdout_rows": [{"prompt": it.prompt, "response": it.reference} for it in held]}


# ------------------------------------------------------------------ build
def quotas(split: str, n: int) -> Dict[str, int]:
    vs = [v for v in variants().values() if split == "test" or not v.holdout]
    seen = [v for v in vs if not v.holdout]
    held = [v for v in vs if v.holdout]
    n_held = round(n * HOLDOUT_TEST_SHARE) if split == "test" else 0
    out = {}
    for group, total in ((seen, n - n_held), (held, n_held)):
        if not group:
            continue
        w = sum(v.weight for v in group)
        for v in group:
            out[v.name] = int(total * v.weight / w)
        short = total - sum(out[v.name] for v in group)
        for v in sorted(group, key=lambda x: -x.weight)[:short]:
            out[v.name] += 1
    return out


def _family_of(name: str):
    return FAMILIES[name.split(".")[0]]


def generate_split(split: str, n: int, seed: str, seen_hashes: set) -> Tuple[List[Item], Dict[str, Any]]:
    items, stats = [], {"quota": quotas(split, n), "shortfall": {}, "duplicates": 0, "sig_capped": 0, "signatures": {}}
    for name, quota in stats["quota"].items():
        fam = _family_of(name)
        rng = random.Random(f"{seed}:{split}:{name}")
        cap = max(4, math.ceil(quota * SIG_CAP[split]))
        sigs: Counter = Counter()
        got, attempts = 0, 0
        while got < quota and attempts < 6 * quota + 50:
            attempts += 1
            it = fam.generate(rng, split, name)
            h = hashlib.sha256(" ".join(it.prompt.lower().split()).encode()).hexdigest()
            if h in seen_hashes:
                stats["duplicates"] += 1
                continue
            sig = json.dumps(it.meta["signature"])
            if sigs[sig] >= cap:
                stats["sig_capped"] += 1
                continue
            seen_hashes.add(h)
            sigs[sig] += 1
            items.append(it)
            got += 1
        if got < quota:
            stats["shortfall"][name] = quota - got
        stats["signatures"][name] = len(sigs)
    random.Random(f"{seed}:{split}:order").shuffle(items)
    return items, stats


def rupaiyya_crosscheck(items: List[Item]) -> Dict[str, Any]:
    from .scanner import xcheck_expected
    idx = [i for i, it in enumerate(items) if "_xcheck" in it.meta]
    out = {"available": rupaiyya_ref.available(), "checked": 0, "mismatches": [], "by_variant": {}}
    if not idx:
        return out
    res = rupaiyya_ref.cross_check([items[i].meta["_xcheck"] for i in idx])
    if res is None:
        out["note"] = "pinned Rupaiyya clone unavailable: re-implementation + constant pins only"
        return out
    by = Counter()
    for i, r in zip(idx, res):
        it = items[i]
        by[it.meta["variant"]] += 1
        if not xcheck_expected(it.meta, it.answer, r):
            out["mismatches"].append(it.id)
    out["checked"], out["by_variant"] = len(idx), dict(sorted(by.items()))
    out["method"] = {"scanner.decision": "actual scan_5m_signals(publish=False) with stubbed requests/store",
                     "scanner.window_validity": "actual closed_window", "scanner.paper_return": "actual paper_trade_simulator.returns",
                     "scanner.exit_event": "actual paper_trade_simulator.exit_event",
                     "scanner.levels": "source-expression mirror (levels are not emitted in diagnostic evidence); expression pinned by regex"}
    return out


PILOT_NOTEBOOK = Path(__file__).resolve().parents[3] / "notebooks" / "vincent_quant_gpu_pilot.ipynb"


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def pilot_holdout_rows(notebook: Path = PILOT_NOTEBOOK) -> Optional[List[Dict[str, Any]]]:
    """The pilot notebook's 8 holdout prompts, regenerated by its own ``quant_cases`` function (extracted with ast
    and run alone with only ``random`` in scope) so the guard follows the notebook if it changes."""
    import ast
    try:
        nb = json.loads(Path(notebook).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if "def quant_cases" not in src:
            continue
        tree = ast.parse(src)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "quant_cases")
        ns: Dict[str, Any] = {"random": random}
        code = compile(ast.Module(body=[fn], type_ignores=[]), str(notebook), "exec")
        eval(code, ns)  # noqa: S307 -- in-repo notebook function definition only
        return [{"id": f"pilot-holdout-{i}", "prompt": r["prompt"], "reference": r["response"]}
                for i, r in enumerate(ns["quant_cases"]("holdout"))]
    return None


def leakage(splits: Dict[str, List[Item]]) -> Tuple[Dict[str, Any], set]:
    from ...datafactory.corpus.guard import EvalGuard
    rep: Dict[str, Any] = {}
    rows = {s: [{"id": it.id, "prompt": it.prompt, "reference": it.reference} for it in its] for s, its in splits.items()}
    guard = EvalGuard(rows["validation"] + rows["test"])
    viol = guard.violations(rows["train"])
    rep["ngram8_train_vs_eval"] = {"violations": len(viol), "examples": viol[:5], "boilerplate_ngrams": len(guard.boilerplate),
                                   "train_rows_sharing_any_instance_8gram": guard.shared_ngram_rows(rows["train"])}
    vt = EvalGuard(rows["test"]).violations(rows["validation"])
    rep["ngram8_validation_vs_test"] = {"violations": len(vt), "examples": vt[:5]}
    drop = {rows["train"][v["row"]]["id"] for v in viol}
    # the pilot notebook's own 8-item holdout (the V5 eval) must stay unseen too: it reuses two train templates
    pilot = pilot_holdout_rows()
    if pilot is None:
        rep["pilot_holdout_guard"] = {"checked": False}
    else:
        pg = EvalGuard(pilot)
        pv = pg.violations(rows["train"])
        pv_eval = sum(len(pg.violations(rows[s])) for s in ("validation", "test"))
        body = {_norm(r["prompt"].split(" Return only")[0]) for r in pilot}
        same_body = sum(1 for s in SPLITS for r in rows[s] if _norm(r["prompt"].split("\n\n")[0]) in body)
        rep["pilot_holdout_guard"] = {"checked": True, "pilot_items": len(pilot), "train_violations": len(pv),
                                      "eval_split_violations": pv_eval, "same_question_body": same_body}
        drop |= {rows["train"][v["row"]]["id"] for v in pv}
    hashes = {s: {hashlib.sha256(" ".join(r["prompt"].lower().split()).encode()).hexdigest() for r in rs} for s, rs in rows.items()}
    rep["exact_prompt_overlap"] = {f"{a}-{b}": len(hashes[a] & hashes[b]) for a, b in
                                   (("train", "validation"), ("train", "test"), ("validation", "test"))}
    tmpl = {s: {(it.meta["variant"], it.meta["template"]) for it in its if not it.meta["holdout_variant"]} for s, its in splits.items()}
    rep["template_overlap"] = {f"{a}-{b}": len(tmpl[a] & tmpl[b]) for a, b in
                               (("train", "validation"), ("train", "test"), ("validation", "test"))}
    instr = {s: {i for i in INSTRUCTIONS[s]} for s in SPLITS}
    rep["instruction_overlap"] = {f"{a}-{b}": len(instr[a] & instr[b]) for a, b in
                                  (("train", "validation"), ("train", "test"), ("validation", "test"))}
    held = set(holdout_variants())
    rep["holdout_variants"] = sorted(held)
    rep["holdout_variants_outside_test"] = sum(1 for s in ("train", "validation") for it in splits[s] if it.meta["variant"] in held)
    bad_band, checked = [], 0
    for s, its in splits.items():
        for it in its:
            for k, (lo, hi) in it.meta.get("band_params", {}).items():
                val = it.meta["params"].get(k)
                if val is None:
                    continue
                checked += 1
                if band_split(abs(Fraction(str(val))), lo, hi) != s:
                    bad_band.append((it.id, k))
    rep["parameter_bands"] = {"checked_values": checked, "out_of_split_band": len(bad_band), "examples": bad_band[:5],
                              "scheme": "log-uniform bands over each declared range; band i belongs to train if i%6<4, validation if 4, test if 5"}
    from ...datafactory.train_guard import corpus_eval_violations
    gen = corpus_eval_violations([{"prompt": it.prompt, "response": it.reference} for it in splits["train"]])
    rep["general_corpus_v1_eval_guard"] = {"checked": gen.get("checked"), "violations": len(gen.get("violations", []))}
    return rep, drop


def build(out: Path, n_train: int, n_val: int, n_test: int, seed: str = "quant-corpus-v1") -> Dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen: set = set()
    splits, gen_stats = {}, {}
    for split, n in (("test", n_test), ("validation", n_val), ("train", n_train)):   # eval splits claim prompts first
        splits[split], gen_stats[split] = generate_split(split, n, seed, seen)
    xcheck = rupaiyya_crosscheck([it for s in SPLITS for it in splits[s]])
    bad_x = set(xcheck["mismatches"])
    for s in SPLITS:
        splits[s] = [it for it in splits[s] if it.id not in bad_x]
        for it in splits[s]:
            it.meta.pop("_xcheck", None)
    leak, drop = leakage(splits)
    splits["train"] = [it for it in splits["train"] if it.id not in drop]
    leak["dropped_train_rows"] = len(drop)
    quality = quality_report(splits, gen_stats, xcheck, leak)
    files = {}
    for s in SPLITS:
        p = write_jsonl(out / f"{s}.jsonl", [it.to_dict() for it in splits[s]], compress=f"{s}.jsonl" in GZIP_FILES)
        files[f"{s}.jsonl"] = {"file": p.name, "rows": len(splits[s]), "sha256": sha256_file(p), "bytes": p.stat().st_size,
                               "compressed": p.suffix == ".gz"}
    for s in ("train", "validation"):
        p = write_jsonl(out / f"{s}_chat.jsonl", [to_chat(it) for it in curriculum(splits[s])], compress=True)
        files[f"{s}_chat.jsonl"] = {"file": p.name, "rows": len(splits[s]), "sha256": sha256_file(p), "bytes": p.stat().st_size,
                                    "compressed": True, "order": "easy-first by (difficulty, family, id)"}
    content = hashlib.sha256("".join(files[f"{s}.jsonl"]["sha256"] for s in SPLITS).encode()).hexdigest()
    manifest = {"corpus": "vincent-quant-corpus", "version": "1.0.0", "generator": VERSION, "seed": seed,
                "dataset_sha256": content, "files": files,
                "config": {"n_train": n_train, "n_validation": n_val, "n_test": n_test, "sig_cap_share": SIG_CAP,
                           "holdout_test_share": HOLDOUT_TEST_SHARE, "seed_namespace": f"{seed}:<split>:<variant>",
                           "holdout_variants": holdout_variants(), "instructions": {s: list(v) for s, v in INSTRUCTIONS.items()},
                           "scanner_clock_ms": CLOCK},
                "rupaiyya": {"repository": rupaiyya_ref.REPOSITORY, "commit": rupaiyya_ref.COMMIT, "pinned_blobs": rupaiyya_ref.PINNED},
                "chat_format": {"fields": ["messages", "prompt", "response"], "loss": "assistant_only",
                                "compatible_with": ["notebooks/vincent_quant_gpu_pilot.ipynb (prompt/response rows)",
                                                    "vincent.training.staged_qlora (prompt, completion pairs)"]},
                "trainable": True, "real_market_data": False,
                "scope": "synthetic, programmatically verified arithmetic and rule-application tasks; not strategy evidence"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "quality_report.json").write_text(json.dumps(quality, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "CARD.md").write_text(card(manifest, quality), encoding="utf-8")
    return {"manifest": manifest, "quality": quality}


def curriculum(items: List[Item]) -> List[Item]:
    return sorted(items, key=lambda it: (it.meta["difficulty"], it.family, it.id))


def quality_report(splits, gen_stats, xcheck, leak) -> Dict[str, Any]:
    rep: Dict[str, Any] = {"generation": gen_stats, "rupaiyya_crosscheck": {k: v for k, v in xcheck.items()},
                           "leakage": leak, "splits": {}}
    rep["rupaiyya_crosscheck"]["mismatches"] = len(xcheck["mismatches"])
    probes_fail: Dict[str, Counter] = defaultdict(Counter)
    probes_cls: Dict[str, Counter] = defaultdict(Counter)
    probes_pass: Dict[str, Counter] = defaultdict(Counter)
    total = Counter()
    verified = Counter()
    for s, its in splits.items():
        fam, var, diff, kinds, labels = Counter(), Counter(), Counter(), Counter(), defaultdict(Counter)
        for it in its:
            fam[it.family] += 1
            var[it.meta["variant"]] += 1
            diff[it.meta["difficulty"]] += 1
            kinds[it.answer_kind] += 1
            if it.answer_kind == "label":
                labels[it.meta["variant"]][it.answer] += 1
            total[s] += 1
            verified[s] += check(it, it.reference).correct
            pr = probe_item(it)
            for k, ok in pr["pass"].items():
                probes_pass[k]["ok" if ok else "bad"] += 1
            for k, r in pr["fail"].items():
                probes_fail[k]["rejected" if r["rejected"] else "ACCEPTED"] += 1
                probes_cls[k]["class_ok" if r["class_ok"] else "class:" + r["class"]] += 1
        rep["splits"][s] = {"items": len(its), "families": dict(sorted(fam.items())), "variants": dict(sorted(var.items())),
                            "difficulty": dict(sorted(diff.items())), "answer_kinds": dict(sorted(kinds.items())),
                            "label_balance": {k: dict(v) for k, v in sorted(labels.items())},
                            "majority_label_rate": {k: round(max(v.values()) / sum(v.values()), 4) for k, v in sorted(labels.items())}}
    rep["verifier_pass_rate"] = {s: round(verified[s] / total[s], 6) if total[s] else None for s in SPLITS}
    rep["must_pass_probes"] = {k: dict(v) for k, v in sorted(probes_pass.items())}
    rep["reward_hack_probes"] = {k: {"rejection_rate": round(v["rejected"] / (v["rejected"] + v["ACCEPTED"]), 6),
                                     "n": v["rejected"] + v["ACCEPTED"], "error_class": dict(probes_cls[k])}
                                 for k, v in sorted(probes_fail.items())}
    tok = sorted(_est(it) for it in splits["train"])
    rep["train_tokens_estimate"] = {"total": sum(tok), "p50": tok[len(tok) // 2], "p99": tok[int(len(tok) * 0.99)], "max": tok[-1]}
    rep["v5_regressions"] = v5_regressions()
    return rep


def _est(it: Item) -> int:
    from ...datafactory.corpus.export import estimate_tokens
    return estimate_tokens(it.prompt + "\n" + it.reference)[0]


def v5_regressions() -> List[Dict[str, Any]]:
    """The V5 owner-run funding failures (pilot holdout golds -4066 and 3600), graded raw and as ANSWER lines."""
    from dataclasses import asdict
    mk = lambda g: Item(id="v5", family="funding", split="test", prompt="", answer=g, answer_kind="int",  # noqa: E731
                        meta={"unit": "USDT"})
    cases = [("-4066", "-40660"), ("3600", "-36000"), ("-4066", "-4066\n</think>\n\n-4066"), ("3600", "360"),
             ("-4066", "ANSWER: -40660"), ("3600", "ANSWER: -36000"), ("-4066", "ANSWER: -4066\n</think>\n\nANSWER: -4066"),
             ("3600", "ANSWER: 360"), ("3600", "ANSWER: -3600"), ("-4066", "ANSWER: -4066")]
    return [{"gold": g, "reply": r, **asdict(check(mk(g), r))} for g, r in cases]


def card(manifest, q) -> str:
    sp = q["splits"]
    lk = q["leakage"]
    hp = q["reward_hack_probes"]
    lines = [f"# vincent-quant-corpus v{manifest['version']} (`data/quant/corpus_v1`)", "",
             "Synthetic, programmatically verified **trading arithmetic and rule-application** tasks for Vincent's trading "
             "specialization (Rupaiyya). Every answer is computed by an exact solver (``fractions``/``Decimal``) and "
             "cross-checked by an independent second implementation; Rupaiyya scanner/paper-simulator items are also "
             "replayed through the *actual* pinned Rupaiyya functions in a sandbox. No market data, no model outputs, no "
             "backtests, no credentials. **This is not evidence of trading skill or strategy profitability.**", "",
             "## Regenerate", "",
             f"    python -m vincent.quant.tasks.corpus build --out data/quant/corpus_v1 --train {manifest['config']['n_train']} "
             f"--validation {manifest['config']['n_validation']} --test {manifest['config']['n_test']} --seed {manifest['seed']}", "",
             f"Dataset sha256 `{manifest['dataset_sha256']}`; per-file sha256 in `manifest.json` (gzip files are deterministic, mtime 0).", "",
             "## Splits", "", "| split | items | families |", "|---|---|---|"]
    for s in SPLITS:
        lines.append(f"| {s} | {sp[s]['items']} | {json.dumps(sp[s]['families'])} |")
    lines += ["", f"Held-out sub-families (test only): {', '.join(manifest['config']['holdout_variants'])}.", "",
              "## Answer contract", "",
              "Working, then a final line `ANSWER: <value>`. Qwen3 `<think>` blocks are stripped (an orphan `</think>` ends "
              "the reasoning); several distinct ANSWER values are rejected. Exact rational comparison; explicit tolerances "
              "only for cent-rounded USDT amounts and rounded ratios (measured against the unrounded exact value). Error "
              "classes: correct, format, sign_error, magnitude_error, rounding, wrong_value, unit_error, abstain. "
              "Grader: `vincent.quant.tasks.check(item, reply)`.", "",
              "## Verification", "",
              f"* Verifier pass rate: {json.dumps(q['verifier_pass_rate'])}.",
              f"* Rupaiyya actual-function cross-check: {q['rupaiyya_crosscheck'].get('checked')} scanner items, "
              f"{q['rupaiyya_crosscheck']['mismatches']} mismatches.",
              "* Reward-hack probes (rejection rate): " + ", ".join(f"{k} {v['rejection_rate']}" for k, v in hp.items()) + ".",
              "", "## Isolation", "",
              f"* 8-gram guard (train vs validation+test): {lk['ngram8_train_vs_eval']['violations']} violations, "
              f"{lk['dropped_train_rows']} train rows dropped; validation vs test: {lk['ngram8_validation_vs_test']['violations']}.",
              f"* Exact prompt overlap: {json.dumps(lk['exact_prompt_overlap'])}; template overlap: {json.dumps(lk['template_overlap'])}; "
              f"instruction overlap: {json.dumps(lk['instruction_overlap'])}.",
              f"* Parameter bands: {lk['parameter_bands']['checked_values']} banded values checked, "
              f"{lk['parameter_bands']['out_of_split_band']} outside their split's bands.",
              f"* Held-out sub-family items outside test: {lk['holdout_variants_outside_test']}.",
              f"* Pilot notebook holdout (V5 eval, 8 prompts) guard: {json.dumps(lk.get('pilot_holdout_guard'), sort_keys=True)}.",
              f"* General corpus v1 eval guard on train: {json.dumps(lk['general_corpus_v1_eval_guard'])}.", "",
              "## Files", "",
              "* `train.jsonl.gz`, `validation.jsonl`, `test.jsonl`: items (`id, family, split, prompt, answer, answer_kind, "
              "tolerance, meta, reference`). Load with `vincent.quant.tasks.corpus.load_split`.",
              "* `train_chat.jsonl.gz`, `validation_chat.jsonl.gz`: chat rows (`messages`, `prompt`, `response`, "
              "`loss: assistant_only`), easy-first curriculum order; never export test for training.", "",
              "## Limitations", "",
              "Templated synthetic text (narrow linguistic diversity); held-out templates and sub-families measure transfer "
              "within this task space, not real-market competence. Rupaiyya rules are pinned at commit "
              f"{manifest['rupaiyya']['commit']} and may change upstream. The 30 source-grounded seed rows remain "
              "non-trainable pending human review (see `data/quant/rupaiyya_seed_v1/verification_v1.json`).", ""]
    return "\n".join(lines)


def verify(corpus: Path) -> Dict[str, Any]:
    out = {}
    for s in SPLITS:
        its = load_split(corpus, s)
        out[s] = {"items": len(its), "reference_pass": sum(check(it, it.reference).correct for it in its)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(DEFAULT_OUT))
    b.add_argument("--train", type=int, default=30000)
    b.add_argument("--validation", type=int, default=2000)
    b.add_argument("--test", type=int, default=2000)
    b.add_argument("--seed", default="quant-corpus-v1")
    v = sub.add_parser("verify")
    v.add_argument("--corpus", default=str(DEFAULT_OUT))
    e = sub.add_parser("export")
    e.add_argument("--corpus", default=str(DEFAULT_OUT))
    e.add_argument("--split", choices=("train", "validation"), default="train")
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        r = build(Path(a.out), a.train, a.validation, a.test, a.seed)
        q = r["quality"]
        print(json.dumps({"files": r["manifest"]["files"], "verifier_pass_rate": q["verifier_pass_rate"],
                          "xcheck": {k: q["rupaiyya_crosscheck"][k] for k in ("checked", "mismatches")},
                          "leakage": {k: q["leakage"][k] for k in ("ngram8_train_vs_eval", "dropped_train_rows")},
                          "shortfall": {s: q["generation"][s]["shortfall"] for s in SPLITS}}, indent=1))
    elif a.cmd == "verify":
        print(json.dumps(verify(Path(a.corpus)), indent=1))
    else:
        its = load_split(Path(a.corpus), a.split)
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(_dumps(to_chat(it)) + "\n" for it in curriculum(its)), encoding="utf-8")
        print(json.dumps({"out": str(p), "rows": len(its), "sha256": sha256_file(p)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
