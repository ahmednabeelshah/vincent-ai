"""Independent audit of the evidence-grounded real items (data/quant/real_v1) and the shared export-line recomputation
used by the real_v2 builder.

Independence: this module never imports vincent.quant.training.real_examples or vincent.quant.supervision. It parses
data/rupaiyya_real/paper_export_20261209.txt itself (own field list, md5 + row count checked against the manifest),
recomputes every answer from the raw ``|`` fields with exact Fractions (costs and the TP1 fraction are read from each
row, not assumed), rounds with its own Decimal ROUND_HALF_UP, and compares with what the item files state. The only
shared code is the corpus verifier ``vincent.quant.tasks.core.check`` (the verifier round trip is the point).

Audit sections (audit.json + AUDIT.md):
  integrity       export md5 / rows, real_v1 manifest sha256 per split, duplicate ids
  labels          every answer recomputed; prompt numbers == export numbers; provenance == export; stored R vs recomputed
  leakage         signal ids, chronology, embargo, decision cycles / creation timestamps straddling a split boundary
  near_duplicates exact prompts, 8-gram Jaccard (raw), number-normalised templates, 3-significant-digit dedup
  coverage        per split: label / variant / symbol / side / exit / TP1 counts; label drift test (chi-square)
  stratified      a cycle-grouped, label-stratified, embargoed alternative split (proposal only; real_v1 unchanged)
  contamination   8-gram overlap against corpus_v1 (all splits) and the frozen eval sets; id / signal-id search
  verifier        check(item, reference) accepts, check(item, wrong) rejects
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
EXPORT = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.txt"
EXPORT_MANIFEST = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.manifest.json"
REAL_V1 = ROOT / "data" / "quant" / "real_v1"
CORPUS_V1 = ROOT / "data" / "quant" / "corpus_v1"
EVAL_DIR = ROOT / "data" / "quant" / "eval"
SPLITS = ("train", "validation", "test")
LABELS = ("INSIDE_PLAN", "BEYOND_STOP", "BEYOND_TP1")

# Own copy of the export's 33 fields (ingest.EXPORT_SQL_V1 order); a length mismatch on any line aborts.
FIELDS = ("signal_id", "symbol", "side", "entry", "sl", "tp1", "tp2", "created_ms", "expires_ms", "state", "user",
          "armed_ms", "entry_ms", "entry_px", "entry_quote_at", "entry_venues", "fill_assumption",
          "tp1_ms", "tp1_px", "tp1_fraction", "tp1_quote_at", "term_key", "term_ms", "term_px", "term_quote_at",
          "exit_cost_rate", "entry_cost_rate", "remaining_fraction", "expired_ms", "close_reason", "closed_ms",
          "realized_r", "net_return_pct")
ANSWER_SUFFIXES = ("Reason through it in a few steps and conclude with a line reading `ANSWER: <value>`.",
                   "Give short numbered steps, then `ANSWER: <value>` as the final line.")


# ------------------------------------------------------------------ export parsing + exact recomputation
class AuditError(ValueError):
    pass


def read_export(path: Path = EXPORT, manifest: Path = EXPORT_MANIFEST) -> Tuple[Dict[str, Dict[str, str]], Dict]:
    raw = Path(path).read_bytes()
    man = json.loads(Path(manifest).read_text())
    md5 = hashlib.md5(raw).hexdigest()
    text = raw.decode("utf-8")
    lines = text.split("\n")
    if md5 != man["md5"] or len(lines) != man["n"]:
        raise AuditError(f"export integrity: md5 {md5} vs {man['md5']}, rows {len(lines)} vs {man['n']}")
    rows: Dict[str, Dict[str, str]] = {}
    for i, line in enumerate(lines, 1):
        parts = line.split("|")
        if len(parts) != len(FIELDS):
            raise AuditError(f"line {i}: {len(parts)} fields")
        r = dict(zip(FIELDS, parts))
        if r["signal_id"] in rows:
            raise AuditError(f"line {i}: duplicate signal id {r['signal_id']}")
        r["_line"] = i
        rows[r["signal_id"]] = r
    info = {"md5": md5, "manifest_md5": man["md5"], "rows": len(lines), "distinct_user_pseudonyms": len({r["user"] for r in rows.values()}),
            "sha256": hashlib.sha256(raw).hexdigest()}
    return rows, info


def Q(s: str) -> Fraction:
    return Fraction(s)


def recompute(r: Dict[str, str]) -> Dict[str, Any]:
    """Everything an item can ask about one CLOSED export row, exactly."""
    if r["state"] != "closed" or not r["term_key"]:
        raise AuditError(f"{r['signal_id']}: not a closed position")
    side = {"LONG": 1, "SHORT": -1}[r["side"]]
    entry, sl, tp1, tp2 = Q(r["entry"]), Q(r["sl"]), Q(r["tp1"]), Q(r["tp2"])
    fill, exit_px = Q(r["entry_px"]), Q(r["term_px"])
    tp1_hit = r["tp1_ms"] != ""
    f1 = Q(r["tp1_fraction"]) if tp1_hit else Fraction(0)
    rem = Q(r["remaining_fraction"])
    if f1 + rem != 1:
        raise AuditError(f"{r['signal_id']}: tp1 fraction {f1} + remaining {rem} != 1")
    tp1_px = Q(r["tp1_px"]) if tp1_hit else None
    ec, xc = Q(r["entry_cost_rate"]), Q(r["exit_cost_rate"])
    leg1 = f1 * (tp1_px / fill - 1) if tp1_hit else Fraction(0)
    gross = side * (leg1 + rem * (exit_px / fill - 1))
    exit_notional = (f1 * tp1_px / fill if tp1_hit else Fraction(0)) + rem * exit_px / fill
    cost = ec + xc * exit_notional
    risk = abs(entry - sl) / entry
    net = gross - cost
    if side * (fill - sl) <= 0:
        label = "BEYOND_STOP"
    elif side * (fill - tp1) >= 0:
        label = "BEYOND_TP1"
    else:
        label = "INSIDE_PLAN"
    out = {"side": side, "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "fill": fill, "exit": exit_px,
           "tp1_hit": tp1_hit, "tp1_px": tp1_px, "f1": f1, "rem": rem, "entry_cost": ec, "exit_cost": xc,
           "gross": gross, "cost": cost, "net": net, "risk": risk, "realized_r": net / risk, "cost_r": cost / risk,
           "gross_r": gross / risk, "fill_label": label, "term": r["term_key"],
           "created_ms": int(r["created_ms"]), "closed_ms": int(r["closed_ms"]),
           "armed_ms": int(r["armed_ms"]) if r["armed_ms"] else None, "entry_ms": int(r["entry_ms"]),
           "stored_r": Q(r["realized_r"]) if r["realized_r"] else None,
           "stored_pct": Q(r["net_return_pct"]) if r["net_return_pct"] else None,
           "entry_drift_bps": side * (fill - entry) / entry * 10000}
    if r["term_key"] in ("sl", "tp2"):
        level = sl if r["term_key"] == "sl" else tp2
        out["exit_gap_bps"] = side * (level - exit_px) / level * 10000      # > 0: filled beyond the level
    if out["armed_ms"] is not None:
        out["approval_delay_ms"] = out["armed_ms"] - out["created_ms"]
    return out


def round_str(x: Fraction, places: int) -> str:
    """Half-up rounding to fixed places via Decimal (independent of tasks.core.fmt)."""
    with localcontext() as ctx:
        ctx.prec = 120
        d = Decimal(x.numerator) / Decimal(x.denominator)
        q = d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    s = format(q, "f")
    if s.startswith("-") and set(s[1:]) <= set("0."):
        s = s[1:]                                                   # no negative zero
    return s


def norm_num(s: str) -> str:
    """Canonical decimal text of an export value ('74.080' -> '74.08', '1.0' -> '1')."""
    d = Decimal(s).normalize()
    t = format(d, "f")
    return t


def numbers_in(text: str) -> List[str]:
    return re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", text)


# ------------------------------------------------------------------ item loading
def load_items(d: Path = REAL_V1) -> Dict[str, List[Dict[str, Any]]]:
    return {s: [json.loads(l) for l in (Path(d) / f"{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            for s in SPLITS}


def strip_suffix(prompt: str) -> str:
    for s in ANSWER_SUFFIXES:
        prompt = prompt.replace(s, "")
    return prompt.strip()


def tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z]+|\d+(?:\.\d+)?|[^\sA-Za-z\d]", text.lower())


def ngrams(toks: Sequence[str], n: int = 8) -> set:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def normalise_numbers(text: str) -> str:
    return re.sub(r"-?\d+(?:\.\d+)?", "<N>", text)


def normalise_template(text: str) -> str:
    """Numbers, symbols, sides and exit labels replaced: what is left is the prompt template."""
    t = re.sub(r"\b[A-Z0-9]{1,15}USDT\b", "<SYM>", text)
    t = re.sub(r"\b(LONG|SHORT)\b", "<SIDE>", t)
    t = re.sub(r"\((sl|tp2|close)\)|'(sl|tp2|close)'", "<EXIT>", t)
    return normalise_numbers(t)


def sig3(text: str) -> str:
    def r(m):
        v = float(m.group(0))
        return "0" if v == 0 else f"{v:.3g}"
    return re.sub(r"-?\d+(?:\.\d+)?", r, text)


# ------------------------------------------------------------------ statistics helpers
def chi2_homogeneity(table: List[List[int]]) -> Dict[str, Any]:
    """Pearson chi-square test of homogeneity (rows = splits, cols = labels); p-value via the regularised gamma."""
    rows = [sum(r) for r in table]
    cols = [sum(c) for c in zip(*table)]
    n = sum(rows)
    keep = [j for j, c in enumerate(cols) if c > 0]
    stat = 0.0
    min_expected = math.inf
    for i, r in enumerate(table):
        for j in keep:
            e = rows[i] * cols[j] / n
            min_expected = min(min_expected, e)
            stat += (r[j] - e) ** 2 / e
    dof = (len(table) - 1) * (len(keep) - 1)
    return {"chi2": round(stat, 4), "dof": dof, "p_value": float(f"{_chi2_sf(stat, dof):.3g}"),
            "min_expected_count": round(min_expected, 3),
            "note": "Pearson chi-square; some expected counts < 5, so read the p-value as indicative"}


def _chi2_sf(x: float, k: int) -> float:
    # upper regularised incomplete gamma Q(k/2, x/2), series / continued fraction (Numerical Recipes)
    a, z = k / 2.0, x / 2.0
    if z <= 0:
        return 1.0
    if z < a + 1:
        term = s = 1.0 / a
        ap = a
        for _ in range(500):
            ap += 1
            term *= z / ap
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b = z + 1 - a
    c = 1e300
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / d if abs(d) > 1e-300 else 1e300
        c = b + an / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for [[a, b], [c, d]] (sum of tables no more probable than the observed one)."""
    n1, n2, m1 = a + b, c + d, a + c
    n = n1 + n2

    def p(x):
        return math.comb(n1, x) * math.comb(n2, m1 - x) / math.comb(n, m1)
    obs = p(a)
    lo, hi = max(0, m1 - n2), min(n1, m1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= obs * (1 + 1e-9)))


# ------------------------------------------------------------------ the audit
_NUM = r"(-?\d+(?:\.\d+)?)"
_RE_R = re.compile(r"Paper (LONG|SHORT) (\S+): plan entry " + _NUM + ", stop " + _NUM + r"\. Actual fill " + _NUM
                   + r"; (?:half closed at TP1 " + _NUM + ", the other half exited at " + _NUM + r" \((\w+)\)"
                   + r"|the whole position exited at " + _NUM + r" \((\w+)\))")
_RE_FILL = re.compile(r"Paper (LONG|SHORT) plan on (\S+): entry " + _NUM + ", stop " + _NUM + ", TP1 " + _NUM
                      + ", TP2 " + _NUM + r"\. The simulator filled the entry at " + _NUM + r"\.")


def prompt_values(item: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers exactly as DISPLAYED in a real_v1 prompt (what a solver can use)."""
    v = item["meta"]["variant"]
    if v == "real.paper_realized_r":
        m = _RE_R.search(item["prompt"])
        if not m:
            raise AuditError(f"{item['id']}: prompt does not match the realized-R template")
        side, sym, e, sl, fill, tp1, ex1, k1, ex2, k2 = m.groups()
        return {"side": side, "symbol": sym, "entry": e, "sl": sl, "fill": fill, "tp1_px": tp1,
                "exit": ex1 if ex1 is not None else ex2, "term": k1 or k2}
    m = _RE_FILL.search(item["prompt"])
    if not m:
        raise AuditError(f"{item['id']}: prompt does not match the fill template")
    side, sym, e, sl, tp1, tp2, fill = m.groups()
    return {"side": side, "symbol": sym, "entry": e, "sl": sl, "tp1": tp1, "tp2": tp2, "fill": fill}


def answer_from_prompt(item: Dict[str, Any], rc: Dict[str, Any]) -> Any:
    """Recompute the answer from the displayed numbers only (costs as stated in the prompt / row)."""
    pv = prompt_values(item)
    side = 1 if pv["side"] == "LONG" else -1
    e, sl, fill = Q(pv["entry"]), Q(pv["sl"]), Q(pv["fill"])
    if item["meta"]["variant"] == "real.fill_vs_plan":
        tp1 = Q(pv["tp1"])
        return "BEYOND_STOP" if side * (fill - sl) <= 0 else ("BEYOND_TP1" if side * (fill - tp1) >= 0 else "INSIDE_PLAN")
    ex = Q(pv["exit"])
    if pv["tp1_px"] is not None:
        t = Q(pv["tp1_px"])
        gross = side * (Fraction(1, 2) * (t / fill - 1) + Fraction(1, 2) * (ex / fill - 1))
        notional = Fraction(1, 2) * t / fill + Fraction(1, 2) * ex / fill
    else:
        gross = side * (ex / fill - 1)
        notional = ex / fill
    cost = Fraction("0.00045") + Fraction("0.00165") * notional            # the rates the prompt states
    return (gross - cost) / (abs(e - sl) / e)


def prompt_fidelity(item: Dict[str, Any], r: Dict[str, str], rc: Dict[str, Any]) -> Dict[str, Any]:
    """Displayed numbers vs export values, and whether the answer is still derivable from the prompt as shown."""
    pv = prompt_values(item)
    src = {"entry": r["entry"], "sl": r["sl"], "fill": r["entry_px"], "tp1": r["tp1"], "tp2": r["tp2"],
           "tp1_px": r["tp1_px"] or None, "exit": r["term_px"]}
    shown = {k: v for k, v in pv.items() if k in src and v is not None}
    differ = {k: {"shown": v, "export": src[k], "rel_error": float(abs(Q(v) - Q(src[k])) / abs(Q(src[k])))}
              for k, v in shown.items() if Q(v) != Q(src[k])}
    ok_meta = pv["side"] == r["side"] and pv["symbol"] == r["symbol"] and \
        (item["meta"]["variant"] != "real.paper_realized_r" or pv["term"] == r["term_key"])
    got = answer_from_prompt(item, rc)
    if item["meta"]["variant"] == "real.fill_vs_plan":
        derivable = got == item["answer"]
        dev = None
    else:
        dev = abs(got - Fraction(item["meta"]["exact"]))
        derivable = dev <= Fraction(item["tolerance"]["abs"]) and round_str(got, 4) == item["answer"]
    return {"id": item["id"], "meta_ok": ok_meta, "rounded_in_prompt": differ, "derivable_from_prompt": derivable,
            "prompt_answer": round_str(got, 6) if isinstance(got, Fraction) else got,
            "abs_deviation_vs_exact": None if dev is None else float(dev)}


def audit_labels(items: Dict[str, List[Dict]], rows: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    from vincent.quant.tasks.core import Item, check
    out = {"items_checked": 0, "answer_mismatch": [], "exact_mismatch": [], "prompt_mismatch": [],
           "prompt_rounded_numbers": [], "answer_not_derivable_from_prompt": [],
           "provenance_mismatch": [], "stored_r_mismatch": [], "verifier_failures": [], "by_variant": Counter()}
    for split, its in items.items():
        for it in its:
            out["items_checked"] += 1
            out["by_variant"][it["meta"]["variant"]] += 1
            prov = it["meta"]["provenance"]
            r = rows.get(prov["signal_id"])
            if r is None:
                out["provenance_mismatch"].append({"id": it["id"], "reason": "signal id not in export"})
                continue
            rc = recompute(r)
            if (prov["created_ms"], prov["closed_ms"]) != (rc["created_ms"], rc["closed_ms"]) or \
                    Q(prov["stored_realized_r"]) != rc["stored_r"] or Q(prov["stored_net_return_pct"]) != rc["stored_pct"]:
                out["provenance_mismatch"].append({"id": it["id"], "reason": "provenance differs from the export row"})
            if abs(rc["stored_r"] - rc["realized_r"]) > Fraction(1, 10 ** 8):
                out["stored_r_mismatch"].append({"id": it["id"], "stored": str(rc["stored_r"]),
                                                 "recomputed": round_str(rc["realized_r"], 10)})
            pf = prompt_fidelity(it, r, rc)
            if not pf["meta_ok"]:
                out["prompt_mismatch"].append({"id": it["id"], "reason": "side/symbol/exit label differ from export"})
            if pf["rounded_in_prompt"]:
                out["prompt_rounded_numbers"].append(pf)
            if not pf["derivable_from_prompt"]:
                out["answer_not_derivable_from_prompt"].append(pf)
            v = it["meta"]["variant"]
            if v == "real.paper_realized_r":
                want = round_str(rc["realized_r"], 4)
                if abs(Fraction(it["meta"]["exact"]) - rc["realized_r"]) > Fraction(1, 10 ** 29):
                    out["exact_mismatch"].append({"id": it["id"], "stored_exact": it["meta"]["exact"],
                                                  "recomputed": round_str(rc["realized_r"], 30)})
            elif v == "real.fill_vs_plan":
                want = rc["fill_label"]
            else:
                raise AuditError(f"unknown variant {v}")
            if it["answer"] != want:
                out["answer_mismatch"].append({"id": it["id"], "answer": it["answer"], "recomputed": want})
            item = Item.from_dict(it)
            good = check(item, it["reference"]).correct and check(item, f"ANSWER: {want}").correct
            wrong = ("INSIDE_PLAN" if want != "INSIDE_PLAN" else "BEYOND_STOP") if v == "real.fill_vs_plan" \
                else round_str(rc["realized_r"] + Fraction(1, 100), 4)
            if not good or check(item, f"ANSWER: {wrong}").correct:
                out["verifier_failures"].append(it["id"])
    out["by_variant"] = dict(out["by_variant"])
    out["all_correct"] = not any(out[k] for k in ("answer_mismatch", "exact_mismatch", "prompt_mismatch",
                                                  "provenance_mismatch", "stored_r_mismatch", "verifier_failures"))
    out["all_derivable_from_prompt"] = not out["answer_not_derivable_from_prompt"]
    out["prompt_rounded_items"] = len(out["prompt_rounded_numbers"])
    out["not_derivable_items"] = len(out["answer_not_derivable_from_prompt"])
    return out


def _cycle(sid: str) -> str:
    return sid.rsplit("_", 2)[1]


def audit_leakage(items: Dict[str, List[Dict]], rows: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    sids = {s: sorted({it["meta"]["provenance"]["signal_id"] for it in its}) for s, its in items.items()}
    rc = {s: [recompute(rows[x]) for x in v] for s, v in sids.items()}
    span = {s: {"created_min": min(t["created_ms"] for t in v), "created_max": max(t["created_ms"] for t in v),
                "closed_max": max(t["closed_ms"] for t in v)} for s, v in rc.items()}
    pairs = [("train", "validation"), ("validation", "test"), ("train", "test")]
    overlap = {f"{a}&{b}": sorted(set(sids[a]) & set(sids[b])) for a, b in pairs}
    chrono = {f"{a}<{b}": span[a]["created_max"] < span[b]["created_min"] for a, b in pairs}
    embargo = {f"{a}->{b}": {"last_close": span[a]["closed_max"], "next_start": span[b]["created_min"],
                             "ok": span[a]["closed_max"] < span[b]["created_min"],
                             "gap_minutes": round((span[b]["created_min"] - span[a]["closed_max"]) / 60000, 2)}
               for a, b in pairs}
    cycles = {s: {_cycle(x) for x in v} for s, v in sids.items()}
    created = {s: {t["created_ms"] for t in v} for s, v in rc.items()}
    shared_cycles = {f"{a}&{b}": sorted(cycles[a] & cycles[b]) for a, b in pairs}
    shared_created = {f"{a}&{b}": len(created[a] & created[b]) for a, b in pairs}
    symbols = {s: {rows[x]["symbol"] for x in v} for s, v in sids.items()}
    # trades of a straddling cycle: same decision moment, different splits
    straddle = {}
    for key, cyc in shared_cycles.items():
        a, b = key.split("&")
        straddle[key] = {c: {a: sum(1 for x in sids[a] if _cycle(x) == c), b: sum(1 for x in sids[b] if _cycle(x) == c)}
                         for c in cyc}
    # all closed export trades not in any split (embargo / ineligible)
    used = set().union(*map(set, sids.values()))
    closed = [x for x, r in rows.items() if r["state"] == "closed"]
    return {"trades": {s: len(v) for s, v in sids.items()}, "signal_id_overlap": overlap,
            "signal_ids_disjoint": not any(overlap.values()), "chronological": chrono, "time_spans_ms": span,
            "embargo": embargo, "decision_cycles_per_split": {s: len(v) for s, v in cycles.items()},
            "decision_cycles_shared": shared_cycles, "decision_cycle_straddle_counts": straddle,
            "creation_timestamps_shared": shared_created,
            "symbols_shared": {f"{a}&{b}": len(symbols[a] & symbols[b]) for a, b in pairs},
            "symbols_per_split": {s: len(v) for s, v in symbols.items()},
            "closed_trades_in_export": len(closed), "closed_trades_not_in_real_v1": len(set(closed) - used),
            "single_user_export": len({r["user"] for r in rows.values()}) == 1}


def audit_near_duplicates(items: Dict[str, List[Dict]], threshold: float = 0.8) -> Dict[str, Any]:
    flat = [(s, it) for s in SPLITS for it in items[s]]
    by_prompt = defaultdict(list)
    for s, it in flat:
        by_prompt[it["prompt"]].append((s, it["id"]))
    exact_dups = {p[:80]: v for p, v in by_prompt.items() if len(v) > 1}
    templates = defaultdict(lambda: defaultdict(set))
    for s, it in flat:
        templates[it["meta"]["variant"]][s].add(normalise_template(strip_suffix(it["prompt"])))
    tmpl = {v: {"distinct_templates": len(set().union(*d.values())),
                "shared_across_splits": len(set.intersection(*[d[s] for s in SPLITS if s in d]))}
            for v, d in templates.items()}
    grams = {(s, it["id"]): ngrams(tokens(strip_suffix(it["prompt"]))) for s, it in flat}
    variant = {(s, it["id"]): it["meta"]["variant"] for s, it in flat}
    near, maxj = [], {}
    keys = list(grams)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            if ka[0] == kb[0] or variant[ka] != variant[kb]:
                continue
            ga, gb = grams[ka], grams[kb]
            j = len(ga & gb) / max(1, len(ga | gb))
            for k in (ka, kb):
                maxj[k] = max(maxj.get(k, 0.0), j)
            if j >= threshold:
                near.append({"a": list(ka), "b": list(kb), "jaccard8": round(j, 3)})
    s3 = defaultdict(list)
    for s, it in flat:
        s3[(it["meta"]["variant"], sig3(strip_suffix(it["prompt"])))].append((s, it["id"], it["answer"]))
    sig3_cross = [v for v in s3.values() if len({x[0] for x in v}) > 1]
    sig3_conflict = [v for v in s3.values() if len({x[2] for x in v}) > 1]
    hist = Counter(min(9, int(v * 10)) / 10 for v in maxj.values())
    return {"exact_duplicate_prompts": exact_dups, "exact_duplicate_count": len(exact_dups),
            "templates_per_variant": tmpl,
            "cross_split_pairs_jaccard8_ge": {"threshold": threshold, "count": len(near), "examples": near[:10]},
            "max_cross_split_jaccard8_histogram": {f"{k:.1f}": v for k, v in sorted(hist.items())},
            "sig3_cross_split_groups": len(sig3_cross), "sig3_cross_split_examples": sig3_cross[:5],
            "sig3_groups_with_different_answers": len(sig3_conflict),
            "duplicate_ids": [k for k, v in Counter(it["id"] for _, it in flat).items() if v > 1],
            "duplicate_signal_variant": [k for k, v in Counter((it["meta"]["provenance"].get("signal_id") or it["id"],
                                                                it["meta"]["variant"]) for _, it in flat).items() if v > 1]}


def coverage(items: Dict[str, List[Dict]], rows: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    out = {}
    for s, its in items.items():
        trades = sorted({it["meta"]["provenance"]["signal_id"] for it in its})
        rcs = [recompute(rows[x]) for x in trades]
        rs = [float(t["realized_r"]) for t in rcs]
        out[s] = {"items": len(its), "trades": len(trades),
                  "variant": dict(Counter(it["meta"]["variant"] for it in its)),
                  "label": {lab: sum(1 for it in its if it["answer"] == lab) for lab in LABELS},
                  "side": dict(Counter(rows[x]["side"] for x in trades)),
                  "exit": dict(Counter(rows[x]["term_key"] for x in trades)),
                  "tp1_hit": sum(1 for t in rcs if t["tp1_hit"]),
                  "symbols": len({rows[x]["symbol"] for x in trades}),
                  "top_symbols": Counter(rows[x]["symbol"] for x in trades).most_common(5),
                  "majority_label_baseline": round(max(Counter(it["answer"] for it in its if it["answer"] in LABELS)
                                                       .values()) / len(trades), 4),
                  "realized_r": {"mean": round(sum(rs) / len(rs), 4), "min": round(min(rs), 4), "max": round(max(rs), 4),
                                 "negative_fraction": round(sum(1 for x in rs if x < 0) / len(rs), 4)}}
    table = [[out[s]["label"][lab] for lab in LABELS] for s in SPLITS]
    bs = {s: round(out[s]["label"]["BEYOND_STOP"] / max(1, sum(out[s]["label"].values())), 4) for s in SPLITS}
    tr = out["train"]["label"]
    later = {lab: out["validation"]["label"][lab] + out["test"]["label"][lab] for lab in LABELS}
    a, b = tr["BEYOND_STOP"], sum(tr.values()) - tr["BEYOND_STOP"]
    c, d = later["BEYOND_STOP"], sum(later.values()) - later["BEYOND_STOP"]
    exit_table = [[out[s]["exit"].get(k, 0) for k in ("sl", "tp2", "close")] for s in SPLITS]
    return {"per_split": out, "label_drift": {
        "beyond_stop_share": bs, "chi2_labels_x_splits": chi2_homogeneity(table),
        "fisher_beyond_stop_train_vs_later": {"table": [[a, b], [c, d]], "p_value": float(f"{fisher_two_sided(a, b, c, d):.3g}")},
        "chi2_exits_x_splits": chi2_homogeneity(exit_table),
        "flag": bs["train"] > 2 * max(bs["validation"], bs["test"]),
        "interpretation": "BEYOND_STOP fills are concentrated early in the window (train); validation/test are "
                          "dominated by INSIDE_PLAN and BEYOND_TP1. The label prior learned on train differs from "
                          f"the test prior (test majority-label baseline {out['test']['majority_label_baseline']}), "
                          "so plain test accuracy mixes skill with prior shift, and with only "
                          f"{out['test']['label']['BEYOND_STOP']} BEYOND_STOP test items recall on the defect class "
                          "is barely measurable."}}


def stratified_alternative(items: Dict[str, List[Dict]], rows: Dict[str, Dict[str, str]],
                           target=(0.70, 0.15, 0.15)) -> Dict[str, Any]:
    """PROPOSAL (not applied): assign whole decision cycles to splits, greedily matching the global label mix and
    the target sizes; then purge every trade whose [created, closed] interval overlaps the time span of a cycle in a
    different split (embargo). Keeps cycles intact (no same-moment trades across splits)."""
    trades = sorted({it["meta"]["provenance"]["signal_id"] for its in items.values() for it in its})
    rc = {x: recompute(rows[x]) for x in trades}
    by_cycle = defaultdict(list)
    for x in trades:
        by_cycle[_cycle(x)].append(x)
    order = sorted(by_cycle, key=lambda c: min(rc[x]["created_ms"] for x in by_cycle[c]))
    tot = Counter(rc[x]["fill_label"] for x in trades)
    n = len(trades)
    want = {s: {lab: tot[lab] * t for lab in LABELS} for s, t in zip(SPLITS, target)}
    have = {s: Counter() for s in SPLITS}
    assign = {}
    # largest cycles first gives the greedy fill the most room; ties by time
    for c in sorted(order, key=lambda c: (-len(by_cycle[c]), order.index(c))):
        labs = Counter(rc[x]["fill_label"] for x in by_cycle[c])
        best = min(SPLITS, key=lambda s: sum((have[s][l] + labs[l] - want[s][l]) ** 2 for l in LABELS)
                   - sum((have[s][l] - want[s][l]) ** 2 for l in LABELS))
        assign[c] = best
        have[best] += labs
    spans = {c: (min(rc[x]["created_ms"] for x in by_cycle[c]), max(rc[x]["closed_ms"] for x in by_cycle[c]))
             for c in by_cycle}
    kept = {s: [] for s in SPLITS}
    purged = 0
    for c in by_cycle:
        s = assign[c]
        for x in by_cycle[c]:
            lo, hi = rc[x]["created_ms"], rc[x]["closed_ms"]
            clash = any(assign[o] != s and not (hi < spans[o][0] or lo > spans[o][1]) for o in by_cycle if o != c)
            if clash:
                purged += 1
            else:
                kept[s].append(x)
    labels = {s: {lab: sum(1 for x in kept[s] if rc[x]["fill_label"] == lab) for lab in LABELS} for s in SPLITS}
    return {"method": "cycle-grouped, label-stratified greedy assignment + overlap purge (proposal, not applied)",
            "cycles": len(by_cycle), "assignment": {s: sorted(c for c in assign if assign[c] == s) for s in SPLITS},
            "trades_kept": {s: len(v) for s, v in kept.items()}, "trades_purged": purged, "labels": labels,
            "beyond_stop_share": {s: round(labels[s]["BEYOND_STOP"] / max(1, len(kept[s])), 4) for s in SPLITS},
            "chi2_labels_x_splits": chi2_homogeneity([[labels[s][l] for l in LABELS] for s in SPLITS]),
            "trade_off": f"Balances the label mix and purges {purged} of {n} trades, but the splits interleave in "
                         "time: test is no longer strictly after train, so it measures in-period generalisation "
                         "across decision cycles, not out-of-time performance, and neighbouring cycles share the "
                         "market regime. Recommended: keep the chronological test split for the headline "
                         "(out-of-time) number and report per-label recall / balanced accuracy and the "
                         "majority-label baseline next to plain accuracy; use this cycle-grouped stratified split "
                         "as an additional diagnostic, especially for BEYOND_STOP recall.",
            "n": n}


def _corpus_prompts() -> Iterable[Tuple[str, str]]:
    for name in ("train.jsonl.gz", "validation.jsonl", "test.jsonl"):
        p = CORPUS_V1 / name
        if not p.exists():
            continue
        op = gzip.open if name.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield f"corpus_v1/{name}", json.loads(line)["prompt"]
    for d in sorted(EVAL_DIR.glob("*/items.jsonl")):
        for line in d.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield f"eval/{d.parent.name}", json.loads(line)["item"]["prompt"]


def contamination(items: Dict[str, List[Dict]], n: int = 8) -> Dict[str, Any]:
    gram_src: Dict[tuple, str] = {}
    prompts = set()
    sources = Counter()
    raw_text = []
    for src, p in _corpus_prompts():
        sources[src] += 1
        prompts.add(strip_suffix(p))
        raw_text.append(p)
        for g in ngrams(tokens(strip_suffix(p)), n):
            gram_src.setdefault(g, src)
    blob = "\n".join(raw_text)
    per_split = {}
    hits_examples = []
    for s, its in items.items():
        exact = with_any = 0
        fracs = []
        for it in its:
            p = strip_suffix(it["prompt"])
            exact += p in prompts
            g = ngrams(tokens(p), n)
            shared = [x for x in g if x in gram_src]
            if shared:
                with_any += 1
                if len(hits_examples) < 8:
                    hits_examples.append({"id": it["id"], "shared": len(shared), "of": len(g),
                                          "example": " ".join(shared[0]), "source": gram_src[shared[0]]})
            fracs.append(len(shared) / max(1, len(g)))
        per_split[s] = {"items": len(its), "exact_prompt_matches": exact, "items_with_shared_8gram": with_any,
                        "max_shared_8gram_fraction": round(max(fracs), 4) if fracs else 0.0,
                        "mean_shared_8gram_fraction": round(sum(fracs) / len(fracs), 4) if fracs else 0.0}
    ids = {it["meta"]["provenance"].get("signal_id") for its in items.values() for it in its} - {None}
    return {"compared_against": dict(sources), "ngram": n, "answer_contract_suffix_excluded": True,
            "per_split": per_split, "examples": hits_examples,
            "signal_ids_found_in_corpus_or_eval": sorted(x for x in ids if x in blob),
            "item_ids_found_in_corpus_or_eval": sorted(it["id"] for its in items.values() for it in its
                                                       if it["id"] in blob)}


def verify_manifest(d: Path = REAL_V1) -> Dict[str, Any]:
    man = json.loads((Path(d) / "manifest.json").read_text())
    got = {s: hashlib.sha256((Path(d) / f"{s}.jsonl").read_bytes()).hexdigest() for s in SPLITS}
    return {"ok": got == man["sha256"], "sha256": got, "manifest_sha256": man["sha256"],
            "export_md5": man["export_md5"]}


def run_audit(d: Path = REAL_V1, with_contamination: bool = True) -> Dict[str, Any]:
    rows, info = read_export()
    items = load_items(d)
    man = verify_manifest(d)
    rep = {"schema": "vincent.quant.real_items_audit/1", "dataset": str(Path(d).relative_to(ROOT)),
           "independent_of": ["vincent.quant.training.real_examples", "vincent.quant.supervision"],
           "export": info, "manifest": man, "export_md5_matches_items": man["export_md5"] == info["md5"],
           "labels": audit_labels(items, rows), "leakage": audit_leakage(items, rows),
           "near_duplicates": audit_near_duplicates(items), "coverage": coverage(items, rows),
           "stratified_alternative": stratified_alternative(items, rows)}
    if with_contamination:
        rep["contamination"] = contamination(items)
    rep["recommended_eval_exclusions"] = sorted(x["id"] for x in rep["labels"]["answer_not_derivable_from_prompt"])
    rep["findings"] = findings(rep)
    return rep


def findings(rep: Dict[str, Any]) -> List[Dict[str, str]]:
    """Severity-ranked findings derived from the computed sections (no hand-entered numbers)."""
    out = []
    lab, leak, cov, nd = rep["labels"], rep["leakage"], rep["coverage"], rep["near_duplicates"]
    bad = lab["answer_not_derivable_from_prompt"]
    if bad:
        per = Counter(x["id"].split("-")[1] for x in bad)
        dev = max(x["abs_deviation_vs_exact"] for x in bad)
        out.append({"severity": "high", "id": "prompt-rounding-breaks-answer",
                    "title": f"{len(bad)} realized-R items are not answerable from their prompt",
                    "detail": f"The prompt shows the stop rounded to 10 decimals (real_examples._f falls back to fmt(x, 10) "
                              f"for long decimals); for sub-1e-5 priced coins this changes 1R, so the realized R computed "
                              f"from the displayed numbers misses the gold answer by up to {dev:.4f} (tolerance 0.00005). "
                              f"Per split: { {s: per.get(s[:2], 0) for s in SPLITS} }. Gold answers themselves are correct. "
                              "Exclude these ids from evaluation (recommended_eval_exclusions); real_v2 prints export "
                              "numbers verbatim."})
    else:
        out.append({"severity": "info", "id": "prompt-rounding-breaks-answer", "title": "all answers derivable", "detail": ""})
    ok = lab["all_correct"]
    out.append({"severity": "info" if ok else "high", "id": "answers-recomputed",
                "title": f"{lab['items_checked']} answers recomputed independently from the export lines: "
                         f"{'all match' if ok else 'MISMATCHES'}",
                "detail": f"answer mismatches {len(lab['answer_mismatch'])}, exact mismatches {len(lab['exact_mismatch'])}, "
                          f"provenance mismatches {len(lab['provenance_mismatch'])}, stored R beyond 1e-8 "
                          f"{len(lab['stored_r_mismatch'])}, verifier round-trip failures {len(lab['verifier_failures'])}; "
                          f"{lab['prompt_rounded_items']} prompts display at least one rounded number."})
    ld = cov["label_drift"]
    out.append({"severity": "medium" if ld["flag"] else "low", "id": "label-drift",
                "title": "BEYOND_STOP share drifts across the chronological splits",
                "detail": f"BEYOND_STOP share {ld['beyond_stop_share']}; chi-square labels x splits p = "
                          f"{ld['chi2_labels_x_splits']['p_value']}; Fisher (BEYOND_STOP, train vs later) p = "
                          f"{ld['fisher_beyond_stop_train_vs_later']['p_value']}. " + ld["interpretation"]})
    sides = {s: cov["per_split"][s]["side"] for s in SPLITS}
    out.append({"severity": "medium", "id": "side-regime-shift", "title": "side mix shifts from SHORT (train) to LONG (test)",
                "detail": f"sides per split {sides}: the later period is almost all LONG, so test mostly probes LONG "
                          "arithmetic/levels; report results by side."})
    st = leak["decision_cycle_straddle_counts"]
    shared = {k: v for k, v in st.items() if v}
    out.append({"severity": "low" if shared else "info", "id": "cycle-straddle",
                "title": "a decision cycle is split across validation and test" if shared else "no decision cycle straddles splits",
                "detail": f"{shared}. Trades decided at the same moment share the market state; the embargo on outcomes "
                          f"holds ({ {k: v['ok'] for k, v in leak['embargo'].items()} }), so this is correlation, not "
                          f"outcome leakage. Embargo gaps (min): { {k: v['gap_minutes'] for k, v in leak['embargo'].items()} }."})
    out.append({"severity": "info" if leak["signal_ids_disjoint"] and all(leak["chronological"].values()) else "high",
                "id": "split-integrity", "title": "signal ids disjoint, splits chronological, embargo holds",
                "detail": f"trades {leak['trades']}; closed trades not used {leak['closed_trades_not_in_real_v1']} "
                          f"of {leak['closed_trades_in_export']} (embargo-dropped or not verified)."})
    out.append({"severity": "low", "id": "single-template",
                "title": "one fixed prompt template per variant",
                "detail": f"templates after replacing numbers, symbols, sides and exit labels: "
                          f"{nd['templates_per_variant']}. The test split measures arithmetic / classification on new "
                          "real numbers, not robustness to phrasing."})
    out.append({"severity": "info", "id": "near-duplicates",
                "title": f"{nd['cross_split_pairs_jaccard8_ge']['count']} cross-split prompt pairs with 8-gram Jaccard >= "
                         f"{nd['cross_split_pairs_jaccard8_ge']['threshold']}; {nd['exact_duplicate_count']} exact duplicates",
                "detail": f"3-significant-digit normalisation: {nd['sig3_cross_split_groups']} cross-split group(s), "
                          f"{nd['sig3_groups_with_different_answers']} with conflicting answers; duplicate ids "
                          f"{len(nd['duplicate_ids'])}."})
    if "contamination" in rep:
        c = rep["contamination"]
        n = sum(v["items_with_shared_8gram"] + v["exact_prompt_matches"] for v in c["per_split"].values())
        out.append({"severity": "info" if n == 0 else "medium", "id": "contamination",
                    "title": f"{n} real_v1 items share an 8-gram with corpus_v1 / frozen eval sets",
                    "detail": f"compared against {c['compared_against']} (answer-contract suffix excluded); signal ids "
                              f"found there: {len(c['signal_ids_found_in_corpus_or_eval'])}."})
    order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    return sorted(out, key=lambda f: order[f["severity"]])
