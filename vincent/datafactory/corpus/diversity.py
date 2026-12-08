"""Structural diversity accounting for corpus items (used by the v1 audit and by the v2 builder's per-signature cap).

A *structural signature* is what is left of an item once instance entities are stripped:

* ``template``  -- the generator template id without the instruction frame (``|frame:k``);
* ``skeleton``  -- the prompt with numbers -> ``N``, person names -> ``P``, quoted strings -> ``S``, grid / board rows
                   -> ``G`` and fenced code -> the AST *shape* of the code (node types only, identifiers and constants
                   erased); frames removed; whitespace collapsed;
* ``shape``     -- the AST shape of the gold answer for symbolic math (``x**2+3`` and ``y**2+7`` share it), the AST
                   shape of the reference code for code items, or the JSON type-shape for structured answers.

``signature(item) = sha256(family | template | skeleton | shape)[:16]``. Two items with the same signature differ only
by entity values, so a template can only add *instances*, never new structure. The *template-inflation ratio* of a
family is ``items / distinct signatures``; ``effective diversity`` is the number of distinct signatures after a cap of
``cap`` items per signature (``sum(min(count, cap))`` reported alongside, ``distinct`` is the headline).

Near-duplicate clusters use MinHash (``dedupe.Deduper``) over the symbol-preserving text at Jaccard >= ``threshold``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional

from ..generators.base import NAMES

_NAME_RE = re.compile(r"\b(" + "|".join(map(re.escape, NAMES)) + r")\b")
_FRAME_PREFIXES = ("Evaluation item.", "Solve the following problem.", "Work through this step by step.")
_CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
_GRIDROW = re.compile(r"^[#.SG0-9*A-Za-z]{3,}$")


def ast_shape(src: str, depth: int = 64) -> str:
    """Node-type skeleton of Python source (identifiers, constants and operators' operands erased)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            return "unparsable"
    out: List[str] = []

    def rec(n: ast.AST, d: int) -> None:
        if d > depth:
            return
        out.append(type(n).__name__)
        kids = list(ast.iter_child_nodes(n))
        if kids:
            out.append("(")
            for k in kids:
                rec(k, d + 1)
            out.append(")")
    rec(tree, 0)
    return "".join(out)


def expr_shape(expr: str) -> str:
    e = str(expr).replace("^", "**")
    if re.fullmatch(r"-?\d+(/\d+)?(\.\d+)?", e.strip()):
        return "number"
    return ast_shape(re.sub(r"(\d)([a-z(])", r"\1*\2", e))


def json_shape(x: Any) -> str:
    if isinstance(x, dict):
        return "{" + ",".join(f"{json_shape(v)}" for _, v in sorted(x.items())) + "}"
    if isinstance(x, list):
        return f"[{len(x)}x" + (json_shape(x[0]) if x else "") + "]"
    return type(x).__name__


def skeleton(prompt: str) -> str:
    p = prompt
    for f in _FRAME_PREFIXES:
        if p.startswith(f):
            p = p.split("\n\n", 1)[1] if "\n\n" in p else p
    p = _CODE_RE.sub(lambda m: "<CODE:" + hashlib.sha256(ast_shape(m.group(1)).encode()).hexdigest()[:8] + ">", p)
    lines: List[str] = []
    for line in p.split("\n"):
        s = line.strip()
        if _GRIDROW.fullmatch(s) and not s.isalpha():
            if lines and lines[-1].startswith("<GRID:"):
                h, w = lines[-1][6:-1].split("x")
                lines[-1] = f"<GRID:{int(h) + 1}x{w}>"
            else:
                lines.append(f"<GRID:1x{len(s)}>")
        else:
            lines.append(line)
    p = "\n".join(lines)
    p = _NAME_RE.sub("P", p)
    p = re.sub(r"'[^'\s]*'|\"[^\"\s]*\"", "S", p)          # single-token literals; quoted sentences keep structure
    p = re.sub(r"<GRID:(\d+)x(\d+)>", lambda m: f"<GRID:{m.group(1)}x{m.group(2)}>".replace("0", "o").replace("1", "i")
               .replace("2", "z").replace("3", "e").replace("4", "a").replace("5", "s").replace("6", "b")
               .replace("7", "t").replace("8", "B").replace("9", "g"), p)
    p = re.sub(r"\d+(\.\d+)?", "N", p)
    return re.sub(r"\s+", " ", p).strip()


def answer_shape(item: Dict[str, Any]) -> str:
    v = item["verifier"]
    kind = v["kind"]
    if kind == "math_exact":
        return expr_shape(v["answer"]) if v.get("answer_kind") == "expression" else "number"
    if kind == "code_cases":
        m = _CODE_RE.findall(item.get("reference", ""))
        return ast_shape(m[-1]) if m else "nocode"
    if kind == "plan":
        a = v.get("answer")
        return "impossible" if a == "impossible" else f"plan_len:{len(a)}"
    if "answer" in v:
        return json_shape(v["answer"])
    if kind == "constraints":
        return "|".join(sorted(c.get("type", c.get("kind", "?")) if isinstance(c, dict) else str(c)[:12]
                               for c in v.get("constraints", [])))
    return kind


def template_of(item: Dict[str, Any]) -> str:
    return item.get("template", "").split("|frame:")[0]


def signature(item: Dict[str, Any]) -> str:
    if item.get("signature"):
        return item["signature"]
    parts = [item["family"], template_of(item), skeleton(item["prompt"]), answer_shape(item)]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def near_dup_clusters(items: List[Dict[str, Any]], threshold: float = 0.8) -> Dict[str, Any]:
    from ..dedupe import Deduper
    from .build import symbol_text
    d = Deduper(threshold=threshold)
    rep: Dict[str, str] = {}
    for it in items:
        hit = d.check_and_add(it["id"], symbol_text(it["prompt"]))
        rep[it["id"]] = rep.get(hit, hit) if hit else it["id"]
    sizes = Counter(rep.values())
    multi = [s for s in sizes.values() if s > 1]
    return {"threshold": threshold, "clusters": len(sizes), "items_in_multi_clusters": sum(multi),
            "largest_cluster": max(sizes.values()) if sizes else 0}


def family_diversity(items: Iterable[Dict[str, Any]], *, cap: int = 0, minhash: bool = True,
                     threshold: float = 0.8) -> Dict[str, Any]:
    by: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by[it["family"]].append(it)
    out: Dict[str, Any] = {}
    tot_n = tot_sig = tot_capped = 0
    for fam, rows in sorted(by.items()):
        sigs = Counter(signature(r) for r in rows)
        n = len(rows)
        capped = sum(min(c, cap) for c in sigs.values()) if cap else n
        rec = {"n": n, "templates": len({template_of(r) for r in rows}),
               "skeletons": len({skeleton(r["prompt"]) for r in rows}),
               "answer_shapes": len({answer_shape(r) for r in rows}),
               "signatures": len(sigs), "max_per_signature": max(sigs.values()),
               "template_inflation": round(n / max(1, len(sigs)), 2)}
        if cap:
            rec["after_cap"] = capped
        if minhash:
            rec["near_dup"] = near_dup_clusters(rows, threshold)
        out[fam] = rec
        tot_n += n
        tot_sig += len(sigs)
        tot_capped += capped
    out["_total"] = {"n": tot_n, "signatures": tot_sig, "template_inflation": round(tot_n / max(1, tot_sig), 2),
                     **({"after_cap": tot_capped} if cap else {})}
    return out


def cap_by_signature(items: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    seen: Counter = Counter()
    kept = []
    for it in items:
        s = signature(it)
        if seen[s] < cap:
            seen[s] += 1
            kept.append(it)
    return kept


def difficulty_profile(items: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Raw-cost distribution per family and per bucket: is bucket 1 trivial (min / median cost)?"""
    by: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        d = it["difficulty"]
        by[it["family"]][d.get("bucket", 0)].append(float(d["cost"]))
    out = {}
    for fam, bk in sorted(by.items()):
        allc = sorted(c for v in bk.values() for c in v)
        out[fam] = {"measure": None, "distinct_costs": len(set(allc)),
                    "cost_min": allc[0], "cost_median": allc[len(allc) // 2], "cost_max": allc[-1],
                    "buckets": {str(b): {"n": len(v), "median_cost": sorted(v)[len(v) // 2]} for b, v in sorted(bk.items())}}
    for it in items if isinstance(items, list) else []:
        out[it["family"]]["measure"] = it["difficulty"].get("measure")
    return out


def stable_json(x: Any) -> str:
    return json.dumps(x, sort_keys=True)
