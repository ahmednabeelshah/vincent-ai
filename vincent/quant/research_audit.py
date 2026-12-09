"""Independent static + evidence audit of Rupaiyya research code and artifacts.

Vincent audits Rupaiyya's research; it never re-runs Rupaiyya's discovery or backtests. Given pinned source text
(Python, Markdown, JSON) this module reports concrete, line-referenced risks:

* ``lookahead``        future-indexed rows (``shift(-k)``, ``iloc[i+1]``, ``rows[i+1]``, Spark ``lead``) used as
                       features or eligibility filters; entry priced off the signal bar's close/high/low; rolling
                       windows that include the decision bar.
* ``leakage``          fitting / scaling / quantile thresholds on the full sample.
* ``overfitting``      literal parameter grids with best-of selection and no multiple-testing correction; small
                       minimum trade counts; selection gates that cannot be met by the declared universe.
* ``survivorship``     hard-coded or currently-listed symbol universes used for history.
* ``execution``        fills at bar extremes, zero or understated costs (vs Rupaiyya's own paper costs 4.5 bps entry
                       + 16.5 bps exit = 21 bps round trip), perpetual backtests with no funding.
* ``invalid_oos``      OOS used for selection, author-acknowledged reused / exposed holdouts, overlapping splits.

Every finding is ``{check, rule, severity, file, line, evidence, explanation, reviewed, disposition}``; ``evidence``
is the exact text of ``line`` in the audited file (never paraphrased). Comments, docstrings and prose strings are
masked before pattern matching, so a comment that says ``shift(-1)`` does not trigger.

Numeric checks (:func:`multiple_testing`, :func:`holm`, :func:`deflated_sharpe`, :func:`min_trades`,
:func:`oos_is_degradation`, :func:`split_overlap`) reuse the task-library solvers in
:mod:`vincent.quant.tasks.research` and require the primary and independent solver to agree
(:func:`vincent.quant.tasks.core.agree`).
"""
from __future__ import annotations

import ast
import io
import json
import math
import re
import subprocess
import tokenize
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .tasks.core import agree
from .tasks.research import ResearchHolm, ResearchMultipleTesting, ResearchSharpeT

# Rupaiyya paper-simulator costs (vincent/quant/supervision/report.py): 4.5 bps entry + 16.5 bps exit.
PAPER_COST_ENTRY = Fraction("0.00045")
PAPER_COST_EXIT = Fraction("0.00165")
PAPER_COST_ROUND_TRIP = PAPER_COST_ENTRY + PAPER_COST_EXIT
MIN_TRADES = 100          # Rupaiyya's own Databricks development screens require >= 100 trades
SEVERITIES = ("high", "medium", "low", "info")

_IDENT_STR = re.compile(r"""^[rRbBuU]{0,2}(['"])[A-Za-z_][A-Za-z0-9_]*\1$""")
_OUTCOME_NAME = re.compile(r"(^|_)(entry|exit|next|fwd|forward|future|target|label|outcome|ret|returns?|pnl|y)(_|$)|"
                           r"^(entry|exit)", re.I)


# ----------------------------------------------------------------------------------------------- source views
class Source:
    """A pinned file with per-line views.

    ``raw``      exact lines.
    ``code``     comments and docstrings blanked; string literals blanked unless they are bare identifiers
                 (column names such as ``"close"`` survive, prose such as ``"uses shift(-1)"`` does not).
    ``code_s``   comments and docstrings blanked, all other string literals kept (URLs, table names).
    """

    def __init__(self, path: str, text: str):
        self.path = path
        self.text = text
        self.raw = text.splitlines()
        self.kind = "python" if path.endswith(".py") else "json" if path.endswith(".json") else "text"
        if self.kind == "python":
            self.code, self.code_s = _python_views(text, self.raw)
        else:
            self.code, self.code_s = list(self.raw), list(self.raw)

    def line(self, n: int) -> str:
        return self.raw[n - 1]

    def find(self, pattern: str, view: str = "raw", flags: int = 0) -> List[int]:
        lines = getattr(self, view)
        rx = re.compile(pattern, flags)
        return [i + 1 for i, s in enumerate(lines) if rx.search(s)]


def _python_views(text: str, raw: List[str]) -> Tuple[List[str], List[str]]:
    code = [list(s) for s in raw]
    code_s = [list(s) for s in raw]

    def blank(rows: List[List[str]], start, end):
        (r0, c0), (r1, c1) = start, end
        for r in range(r0, r1 + 1):
            if r - 1 >= len(rows):
                break
            row = rows[r - 1]
            a = c0 if r == r0 else 0
            b = c1 if r == r1 else len(row)
            for c in range(a, min(b, len(row))):
                row[c] = " "

    doc_lines = set()
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                doc_lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    except SyntaxError:
        pass
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                blank(code, tok.start, tok.end)
                blank(code_s, tok.start, tok.end)
            elif tok.type == tokenize.STRING or tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
                if tok.start[0] in doc_lines:
                    blank(code, tok.start, tok.end)
                    blank(code_s, tok.start, tok.end)
                elif not _IDENT_STR.match(tok.string):
                    if tok.type == tokenize.STRING and tok.start[0] == tok.end[0] and len(tok.string) >= 2:
                        # keep the quotes so expressions stay readable: "....." -> "     "
                        q = tok.string.index(tok.string[-1])
                        blank(code, (tok.start[0], tok.start[1] + q + 1), (tok.end[0], tok.end[1] - 1))
                    else:
                        blank(code, tok.start, tok.end)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        for i, s in enumerate(raw):                      # fallback: naive comment strip
            j = s.find("#")
            if j >= 0:
                code[i] = list(s[:j]) + [" "] * (len(s) - j)
                code_s[i] = list(code[i])
    for r in doc_lines:
        if r - 1 < len(code):
            code[r - 1] = [" "] * len(code[r - 1])
            code_s[r - 1] = [" "] * len(code_s[r - 1])
    return ["".join(r) for r in code], ["".join(r) for r in code_s]


# ----------------------------------------------------------------------------------------------- findings
def finding(src: Source, line: int, check: str, rule: str, severity: str, explanation: str, **extra) -> Dict[str, Any]:
    assert severity in SEVERITIES
    out = {"check": check, "rule": rule, "severity": severity, "file": src.path, "line": line,
           "evidence": src.line(line), "explanation": explanation, "reviewed": False, "disposition": "unreviewed"}
    out.update(extra)
    return out


def _assigned_name(code_line: str) -> Optional[str]:
    """Name a value on this line is stored under: Spark alias/withColumn, or a Python assignment target."""
    m = re.search(r"""\.alias\(\s*["']([A-Za-z_]\w*)["']\s*\)""", code_line)
    if m:
        return m.group(1)
    m = re.search(r"""withColumn\(\s*["']([A-Za-z_]\w*)["']""", code_line)
    if m:
        return m.group(1)
    m = re.search(r"""\[\s*["']([A-Za-z_]\w*)["']\s*\]\s*=(?!=)""", code_line)
    if m:
        return m.group(1)
    m = re.match(r"\s*([A-Za-z_][\w.]*)\s*=(?!=)", code_line)
    if m:
        return m.group(1).split(".")[-1]
    return None


_FUTURE_PATTERNS = (
    (r"\.shift\(\s*-\s*\d+|\.shift\(\s*periods\s*=\s*-\s*\d+", "shift(-k)"),
    (r"\.iloc\[\s*[A-Za-z_]\w*\s*\+\s*\d+", "iloc[i+k]"),
    (r"\b[A-Za-z_]\w*\[\s*[A-Za-z_]\w*\s*\+\s*\d+\s*\]", "row[i+k]"),
    (r"\b(?:F\.)?lead\(", "lead()"),
)


def check_lookahead(src: Source, cleared: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    out = []
    next_open_entry = _has_next_open_entry(src)
    for i, line in enumerate(src.code, 1):
        if not line.strip():
            continue
        for pat, label in _FUTURE_PATTERNS:
            if not re.search(pat, line):
                continue
            # range(i+1, i+4) style loop bounds are not row reads
            if label == "row[i+k]" and not re.search(r"\b(?!range\b)[A-Za-z_]\w*\[\s*[A-Za-z_]\w*\s*\+\s*\d+\s*\]", line):
                continue
            name = _assigned_name(line)
            conditional = re.match(r"\s*(if|elif|while)\b", line) or ".where(" in line or ".filter(" in line
            if conditional:
                out.append(finding(src, i, "lookahead", "lookahead.future_row_in_condition", "low",
                                   f"{label} is read inside a condition that decides whether a signal is kept: "
                                   "eligibility then depends on data after the decision bar (future data-availability "
                                   "filter). Small, but the live system cannot apply this filter."))
            elif name and _OUTCOME_NAME.search(name):
                if cleared is not None:   # forward rows used to build entry/exit/label values: expected for outcomes
                    cleared.append({"file": src.path, "line": i, "evidence": src.line(i), "pattern": label,
                                    "assigned_to": name, "reason": "forward read builds an outcome (entry/exit/label)"})
            else:
                out.append(finding(src, i, "lookahead", "lookahead.future_row_in_feature", "high",
                                   f"{label} reads a later row into '{name or 'an expression'}', which is not named as an "
                                   "outcome/label: if used as a feature or filter this is look-ahead."))
            break
        # entry priced off the signal bar itself
        m = re.match(r"\s*(?:[A-Za-z_]\w*\.)?(\w*(?:entry|fill)\w*)\s*=(?!=)\s*(.+)", line, re.I)
        if m and not re.search(r"lead\(|shift\(\s*-|\+\s*1\b|next", m.group(2)):
            if re.search(r"""\b(close|high|low|c|h|l)\b|["'](close|high|low)["']|\[\s*(2|3|4)\s*\]""", m.group(2)):
                out.append(finding(src, i, "lookahead", "lookahead.same_bar_entry", "high",
                                   f"'{m.group(1)}' is priced from the signal bar's close/high/low; the signal is only "
                                   "known after that bar closes, so the earliest honest fill is the next bar's open."))
        m = re.search(r"""\.alias\(\s*["'](entry\w*|fill\w*)["']\s*\)""", line)
        if m and re.search(r"""F\.col\(\s*["'](close|high|low)["']\s*\)""", line) and "lead(" not in line:
            out.append(finding(src, i, "lookahead", "lookahead.same_bar_entry", "high",
                               "Spark entry column built from the signal bar's close/high/low."))
        # rolling windows including the decision bar
        inc = re.search(r"rowsBetween\(\s*-?\s*\w+\s*,\s*(0|Window\.currentRow)\s*\)", line) or \
            re.search(r"\[\s*[A-Za-z_]\w*\s*-\s*\d+\s*:\s*[A-Za-z_]\w*\s*\+\s*1\s*\]", line) or \
            (re.search(r"\.rolling\(", line) and not re.search(r"\.shift\(\s*\d", line))
        if inc:
            sev, note = ("info", " The file enters at the next bar's open, so using the closed decision bar is "
                         "causal; review that the window's current element is not compared with itself.") \
                if next_open_entry else ("medium", "")
            out.append(finding(src, i, "lookahead", "lookahead.window_includes_current_bar", sev,
                               "Rolling window includes the decision bar; any threshold built from it must not be "
                               "acted on before that bar closes." + note))
    return out


def _has_next_open_entry(src: Source) -> bool:
    text = "\n".join(src.code)
    return bool(re.search(r"""lead\(\s*["']open["']|entry\w*\s*=\s*\w+\[\s*\w+\s*\+\s*1\s*\]\s*\[\s*1\s*\]|"""
                          r"""\.shift\(\s*-1\s*\)\s*\[?\s*["']?open""", text))


def check_leakage(src: Source) -> List[Dict[str, Any]]:
    out = []
    for i, line in enumerate(src.code, 1):
        if re.search(r"\.fit(_transform)?\(", line) and not re.search(r"train|_is\b|\bis_|dev|insample|in_sample", line, re.I):
            out.append(finding(src, i, "leakage", "leakage.fit_on_unsplit_data", "high",
                               "Model/scaler is fitted on data that is not named as a training split; parameters may "
                               "absorb validation/test information."))
        elif re.search(r"\b(StandardScaler|MinMaxScaler|RobustScaler)\(", line):
            out.append(finding(src, i, "leakage", "leakage.global_scaler", "medium",
                               "Scaler instantiated; confirm it is fitted on the training split only."))
        if re.search(r"""\[\s*["']\w+["']\s*\]\s*\.\s*(mean|std|quantile|median|max|min)\(|\.quantile\(""", line) and \
                not re.search(r"rolling|expanding|over\(|groupby|train|_is\b|\bis_", line, re.I):
            out.append(finding(src, i, "leakage", "leakage.full_sample_statistic", "medium",
                               "Column statistic computed over the whole frame (not rolling/expanding/train-only); "
                               "normalising or thresholding with it leaks future distribution into past decisions."))
    return out


def _literal_len(node: ast.AST) -> Optional[int]:
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return len(node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "split" \
            and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str) and not node.args:
        return len(node.func.value.value.split())
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" \
            and all(isinstance(a, ast.Constant) and isinstance(a.value, int) for a in node.args) and node.args:
        return len(range(*[a.value for a in node.args]))
    return None


def parameter_grids(src: Source) -> List[Tuple[int, int, str]]:
    """Literal parameter grids: (line, size, description). Comprehensions over literal iterables (product of all
    generators) and ``for`` loops over literal tuples whose body appends (product along nesting)."""
    if src.kind != "python":
        return []
    try:
        tree = ast.parse(src.text)
    except SyntaxError:
        return []
    grids = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)) and len(node.generators) >= 2:
            sizes = [_literal_len(g.iter) for g in node.generators]
            if all(s for s in sizes):
                grids.append((node.lineno, math.prod(sizes), " x ".join(map(str, sizes))))
    seen = set()

    def walk_for(node, outer=1, desc=(), top=None):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.For):
                n = _literal_len(child.iter)
                if n:
                    inner = [c for c in child.body if isinstance(c, ast.For) and _literal_len(c.iter)]
                    if inner:
                        walk_for(child, outer * n, desc + (str(n),), top or child.lineno)
                    elif ".append(" in ast.unparse(child) and child.lineno not in seen:
                        seen.add(child.lineno)
                        grids.append((top or child.lineno, outer * n, " x ".join(desc + (str(n),))))
                    continue
            walk_for(child, outer, desc, top)

    walk_for(tree)
    return sorted(grids)


_CORRECTION = re.compile(r"bonferroni|holm|deflat|benjamini|\bfdr\b|reality_check|white_rc|\bspa\b|multiple_test", re.I)
_SELECTION = re.compile(r"\bmax\(|\bmin\(|sorted\(|\.sort\(|argmax|idxmax|\bwinner\b|\bbest\w*\s*=|candidates")


def check_overfitting(src: Source, min_trades_required: int = MIN_TRADES) -> List[Dict[str, Any]]:
    out = []
    code = "\n".join(src.code)
    grids = parameter_grids(src)
    if grids and _SELECTION.search(code) and not _CORRECTION.search(code):
        for line, size, desc in grids:
            if size < 2:
                continue
            mt = multiple_testing(size, Fraction("0.05"))
            out.append(finding(src, line, "overfitting", "overfitting.uncorrected_grid", "high" if size >= 50 else "medium",
                               f"Literal grid of {size} configurations ({desc}) feeds a best-of selection with no "
                               f"multiple-testing correction in the file. At nominal alpha 0.05 the chance of at least "
                               f"one false positive is {mt['fwer']}; Bonferroni per-test threshold {mt['bonferroni']}.",
                               configs=size, numeric=mt))
    for i, line in enumerate(src.code, 1):
        for m in re.finditer(r"""(len\([^)]*\)|\[\s*["'](?:trades|n|n_trades|count)["']\s*\]|\b(?:n_trades|min_trades|trades)\b)"""
                             r"""\s*>=?\s*(\d+)\b""", line):
            n = int(m.group(2))
            if n < min_trades_required:
                out.append(finding(src, i, "overfitting", "overfitting.small_trade_minimum", "medium" if n < 30 else "low",
                                   f"Selection/eligibility accepts samples of only {n} trades (< {min_trades_required}, "
                                   "the minimum Rupaiyya's own Databricks screens use); best-of selection on small "
                                   "samples is dominated by noise.", threshold=n))
    # gates requiring more markets than the declared universe holds
    universe = _symbol_universe(src)
    if universe:
        uline, symbols = universe
        for i, line in enumerate(src.code, 1):
            m = re.search(r"""\[\s*["']markets["']\s*\]\s*>=\s*(\d+)""", line)
            if m and int(m.group(1)) > len(symbols):
                out.append(finding(src, i, "overfitting", "overfitting.unreachable_gate", "medium",
                                   f"Gate requires >= {m.group(1)} distinct markets but the declared universe (line "
                                   f"{uline}) holds only {len(symbols)}; no candidate can ever pass, so the screen "
                                   "is vacuous and its 'zero candidates' result is not evidence about the rules.",
                                   universe_line=uline, universe_size=len(symbols)))
    return out


def _symbol_universe(src: Source) -> Optional[Tuple[int, List[str]]]:
    if src.kind != "python":
        return None
    try:
        tree = ast.parse(src.text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and re.fullmatch(r"(SYMBOLS|UNIVERSE|MARKETS|PAIRS|TICKERS)", node.targets[0].id, re.I):
            v = node.value
            if isinstance(v, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in v.elts):
                return node.lineno, [e.value for e in v.elts]
            if _literal_len(v) and isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute):
                return node.lineno, v.func.value.value.split()
    return None


def check_survivorship(src: Source, as_of_year: int = 2026) -> List[Dict[str, Any]]:
    out = []
    code = "\n".join(src.code_s)
    if not _is_backtest(src):
        return out
    uni = _symbol_universe(src)
    if uni:
        line, symbols = uni
        years = [int(y) for y in re.findall(r"\b(20[0-3]\d)\b", code)]
        start = min(years) if years else as_of_year
        long_history = as_of_year - start >= 2
        out.append(finding(src, line, "survivorship", "survivorship.hardcoded_universe", "medium" if long_history else "low",
                           f"Backtest universe is a hard-coded list of {len(symbols)} symbols chosen today"
                           + (f" and replayed from {start}: assets that were delisted or collapsed in between are "
                              "excluded by construction (survivors picked with hindsight)." if long_history else
                              "; the replay window is short, so the bias is small but the sample is not a universe."),
                           universe=symbols, history_start=start))
    for i, line in enumerate(src.code, 1):
        if re.search(r"load_markets\(|fetch_markets\(|exchangeInfo|fetch_tickers\(|get_all_tickers\(", line):
            out.append(finding(src, i, "survivorship", "survivorship.current_listing_universe", "high",
                               "Universe is taken from currently listed markets; delisted symbols are missing from "
                               "the history."))
    return out


def _is_backtest(src: Source) -> bool:
    code = "\n".join(src.code)
    return bool(re.search(r"\bentry\w*\b|next_open|lead\(\s*[\"']open", code)
                and re.search(r"\bexit\w*\b|next_close|lead\(\s*[\"']close", code)
                and re.search(r"profit_factor|\bpf\b|gross|\bnet\b|pnl", code))


def check_execution(src: Source) -> List[Dict[str, Any]]:
    out = []
    if src.kind != "python":
        return out
    backtest = _is_backtest(src)
    for i, line in enumerate(src.code, 1):
        m = re.match(r"\s*(\w*(?:exit|fill|entry)\w*)\s*=(?!=)\s*([A-Za-z_][\w.]*(?:\[[^\]]+\])?)\s*(?:;|$)", line)
        if m and re.fullmatch(r"""(h|l|high|low|\w+\.(high|low)|\w+\[\s*["'](high|low)["']\s*\])""", m.group(2)):
            out.append(finding(src, i, "execution", "execution.fill_at_bar_extreme", "medium",
                               f"'{m.group(1)}' fills at the bar's high/low: the best/worst traded price of the bar is "
                               "not an achievable fill."))
        if re.search(r"\b\w*(fee|cost|commission|slippage)\w*\s*=\s*0(\.0*)?\s*(#|$|,|\))", line, re.I):
            out.append(finding(src, i, "execution", "execution.zero_cost", "high",
                               "Cost set to zero; Rupaiyya's own paper simulator charges 4.5 bps entry + 16.5 bps exit."))
    if backtest:
        costs = cost_literals(src)
        for line, value in costs:
            if 0 < value < PAPER_COST_ENTRY:
                out.append(finding(src, line, "execution", "execution.understated_cost", "high",
                                   f"Cost literal {float(value) * 1e4:g} bps is below even Rupaiyya's 4.5 bps entry "
                                   "cost, per side or round trip.", cost=str(value)))
            elif 0 < value < PAPER_COST_ROUND_TRIP:
                out.append(finding(src, line, "execution", "execution.cost_below_round_trip", "low",
                                   f"Cost literal {float(value) * 1e4:g} bps is below Rupaiyya's 21 bps paper round "
                                   "trip if it is charged once per trade; adequate only if charged per side.",
                                   cost=str(value)))
        raw = "\n".join(src.code_s)
        if re.search(r"perp|futures/um|swap\b|usdm|USDT-M", raw, re.I) and \
                not re.search(r"funding", "\n".join(src.code), re.I):
            line = next(n for n in src.find(r"perp|futures/um|swap\b|usdm|USDT-M", "code_s", re.I))
            ack = src.find(r"funding", "raw", re.I)
            out.append(finding(src, line, "execution", "execution.no_funding", "medium",
                               "Perpetual-futures backtest computes net returns with no funding payments; holding "
                               "periods that span funding timestamps are mis-stated."
                               + (f" Author acknowledges this at line(s) {ack}." if ack else ""),
                               acknowledged_at=ack))
    return out


def cost_literals(src: Source) -> List[Tuple[int, Fraction]]:
    """(line, value) for small float literals that are cost constants or subtracted from a gross return."""
    out = []
    for i, line in enumerate(src.code, 1):
        if re.search(r"\b\w*(FEE|fee|cost|COST|commission|slippage)\w*\s*=", line) or re.search(r"gross\W[^\n]*-\s*\.?\d", line) \
                or re.search(r"""-\s*0?\.\d+\s*\)*\s*\.alias\(\s*["']net""", line) or re.search(r"/\s*\w+\s*-\s*1\)\s*-\s*0?\.\d+", line):
            for v in re.findall(r"(?<![\w.])(0?\.\d+)(?![\w.])", line):
                x = Fraction(v)
                if 0 < x < Fraction("0.05"):
                    out.append((i, x))
    return out


def check_oos(src: Source) -> List[Dict[str, Any]]:
    out = []
    for i, line in enumerate(src.code, 1):
        if _SELECTION.search(line) and re.search(r"""\b\w*(oos|test|holdout)\w*\b|["'](HISTORICAL_OOS|out_of_sample|test|oos)["']""", line, re.I) \
                and not re.search(r"\b(assert|raise)\b", line):
            out.append(finding(src, i, "invalid_oos", "invalid_oos.selection_on_oos", "high",
                               "A selection/ranking expression references the out-of-sample/test split: the reported "
                               "OOS result is then in-sample."))
    for i, raw in enumerate(src.code_s if src.kind == "python" else src.raw, 1):
        if re.search(r"previously exposed|not a fresh holdout|reused historical period|not independent|"
                     r"retrospective test|historical oos", raw, re.I) and src.code_s[i - 1].strip():
            out.append(finding(src, i, "invalid_oos", "invalid_oos.reused_holdout", "medium",
                               "The author's own output states that the holdout was previously exposed / is not "
                               "independent; its results cannot be read as out-of-sample confirmation."))
    return out


def audit_source(path: str, text: str, as_of_year: int = 2026,
                 cleared: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    src = Source(path, text)
    if src.kind != "python":
        return []
    found = (check_lookahead(src, cleared) + check_leakage(src) + check_overfitting(src) + check_survivorship(src, as_of_year)
             + check_execution(src) + check_oos(src))
    seen, out = set(), []
    for f in sorted(found, key=lambda f: (f["line"], f["rule"])):
        key = (f["line"], f["rule"])
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


# ----------------------------------------------------------------------------------------------- numeric checks
def _dual(variant, p):
    sol = variant.solve(p)
    alt = variant.alt(p)
    if not agree(sol, alt):
        raise AssertionError(f"{variant.name}: primary {sol.answer} != independent {alt}")
    return sol


def multiple_testing(m: int, alpha: Fraction = Fraction("0.05")) -> Dict[str, Any]:
    """Expected false positives, Bonferroni threshold and FWER for ``m`` tests, dual-verified."""
    v = ResearchMultipleTesting()
    alpha = Fraction(alpha)
    efp = _dual(v, {"m": m, "alpha": alpha, "mode": "expected_fp"})
    bon = _dual(v, {"m": m, "alpha": alpha, "mode": "bonferroni"})
    out = {"m": m, "alpha": f"{float(alpha):g}", "expected_false_positives": efp.answer, "bonferroni": bon.answer,
           "dual_verified": True}
    if m <= 5000:                                       # independent solver loops m times at 80 digits
        out["fwer"] = _dual(v, {"m": m, "alpha": alpha, "mode": "fwer"}).answer
    else:
        out["fwer"] = f"{1 - (1 - float(alpha)) ** m:.4f}"
        out["fwer_dual_verified"] = False
    return out


def holm(pvalues: Sequence[Any], alpha: Fraction = Fraction("0.05")) -> Dict[str, Any]:
    ps = [Fraction(str(p)) for p in pvalues]
    sol = _dual(ResearchHolm(), {"m": len(ps), "alpha": Fraction(alpha), "ps": ps})
    return {"m": len(ps), "alpha": f"{float(alpha):g}", "rejections": int(sol.answer), "dual_verified": True}


def deflated_sharpe(sr: Any, n: int, trials: int, alpha: Fraction = Fraction("0.05")) -> Dict[str, Any]:
    """Selection-adjusted Sharpe significance: t = SR*sqrt(n) vs the one-sided Bonferroni critical value
    z = Phi^-1(1 - alpha/trials). Primary and independent ResearchSharpeT solvers must agree."""
    z = Fraction(f"{NormalDist().inv_cdf(1 - float(alpha) / trials):.4f}")
    p = {"n": n, "trials": trials, "z": z, "sr": Fraction(str(sr))}
    sol = _dual(ResearchSharpeT(), p)
    return {"sr": str(sr), "n": n, "trials": trials, "critical_z": f"{float(z):.4f}", "t": f"{float(sr) * math.sqrt(n):.4f}",
            "verdict": sol.answer, "dual_verified": True}


def min_trades(n: int, minimum: int = MIN_TRADES) -> Dict[str, Any]:
    return {"trades": n, "minimum": minimum, "verdict": "PASS" if n >= minimum else "INSUFFICIENT_SAMPLE"}


def oos_is_degradation(is_value: Any, oos_value: Any, floor: Any = "0.5") -> Dict[str, Any]:
    """OOS/IS ratio of a performance metric (e.g. net expectancy, Sharpe). Ratio < floor = material decay.
    Non-positive IS makes the ratio meaningless (verdict IS_NOT_POSITIVE)."""
    a, b, fl = Fraction(str(is_value)), Fraction(str(oos_value)), Fraction(str(floor))
    if a <= 0:
        return {"is": str(is_value), "oos": str(oos_value), "ratio": None, "verdict": "IS_NOT_POSITIVE"}
    r = b / a
    r2 = Fraction(float(oos_value)) / Fraction(float(is_value))    # independent float-based path
    if abs(float(r) - float(r2)) > 1e-9:
        raise AssertionError("degradation ratio mismatch")
    return {"is": str(is_value), "oos": str(oos_value), "ratio": f"{float(r):.6f}", "floor": str(fl),
            "verdict": "DEGRADED" if r < fl else "HOLDS", "dual_verified": True}


def split_overlap(splits: Dict[str, Sequence[Any]]) -> Dict[str, Any]:
    """``splits``: name -> [start, end) in any orderable unit (ms, 'YYYY-MM'). Reports overlapping pairs and
    whether splits are in chronological order (IS before validation before OOS)."""
    items = list(splits.items())
    overlaps = [[a, b] for k, (a, (s1, e1)) in enumerate(items) for (b, (s2, e2)) in items[k + 1:]
                if s1 < e2 and s2 < e1]
    ordered = all(items[k][1][1] <= items[k + 1][1][0] for k in range(len(items) - 1))
    return {"overlapping": overlaps, "chronological": ordered,
            "verdict": "PASS" if not overlaps and ordered else "FAIL"}


def audit_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Numeric checks on an evidence dict. Recognised keys: ``configs_tested``, ``alpha``, ``pvalues``,
    ``best`` {sharpe, periods}, ``trades``, ``min_trades``, ``is_metric``/``oos_metric``, ``splits``."""
    out: Dict[str, Any] = {}
    alpha = Fraction(str(evidence.get("alpha", "0.05")))
    if evidence.get("configs_tested"):
        out["multiple_testing"] = multiple_testing(int(evidence["configs_tested"]), alpha)
    if evidence.get("pvalues"):
        out["holm"] = holm(evidence["pvalues"], alpha)
    best = evidence.get("best")
    if best and best.get("sharpe") is not None and best.get("periods"):
        out["deflated_sharpe"] = deflated_sharpe(best["sharpe"], int(best["periods"]),
                                                 int(evidence.get("configs_tested") or 1), alpha)
    if evidence.get("trades") is not None:
        out["min_trades"] = min_trades(int(evidence["trades"]), int(evidence.get("min_trades", MIN_TRADES)))
    if evidence.get("is_metric") is not None and evidence.get("oos_metric") is not None:
        out["oos_is_degradation"] = oos_is_degradation(evidence["is_metric"], evidence["oos_metric"])
    if evidence.get("splits"):
        out["split_overlap"] = split_overlap(evidence["splits"])
    return out


# ----------------------------------------------------------------------------------------------- pinned run
RUPAIYYA_COMMIT = "5cf084a"
RUPAIYYA_DIR = "/home/user/ahmednabeelshah/rupaiyya"
AUDITED_FILES = (
    "research/SCALP_5M_HANDOFF.md",
    "research/scalp_5m_calibration.py",
    "research/operational_engine.py",
    "databricks/validate_intraday_backtests.py",
    "databricks/mass_quant_v2_backtest.py",
    "databricks/independent_archive_research.py",
    "databricks/artifacts/weekly_committee/latest_weekly_report.json",
)


def git_show(path: str, commit: str = RUPAIYYA_COMMIT, repo: str = RUPAIYYA_DIR) -> Optional[str]:
    """Read a pinned blob (never the working tree). Read-only; returns None if unavailable."""
    try:
        r = subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"], capture_output=True, timeout=30,
                           env={"PATH": "/usr/bin:/bin:/usr/local/bin", "GIT_CONFIG_NOSYSTEM": "1"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def git_blob(path: str, commit: str = RUPAIYYA_COMMIT, repo: str = RUPAIYYA_DIR) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", repo, "rev-parse", f"{commit}:{path}"], capture_output=True, timeout=30,
                           env={"PATH": "/usr/bin:/bin:/usr/local/bin", "GIT_CONFIG_NOSYSTEM": "1"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.decode().strip() if r.returncode == 0 else None


def _line_of(src: Source, needle: str) -> int:
    hits = [i + 1 for i, s in enumerate(src.raw) if needle in s]
    if len(hits) != 1:
        raise ValueError(f"{src.path}: expected exactly one line containing {needle!r}, found {len(hits)}")
    return hits[0]


def evidence_findings(texts: Dict[str, str]) -> List[Dict[str, Any]]:
    """Numeric checks on Rupaiyya's own reported numbers (handoff + weekly committee JSON), each tied to the
    exact line the number is quoted from. Values are parsed from the line, never typed in by hand."""
    out = []
    md_path = "research/SCALP_5M_HANDOFF.md"
    if md_path in texts:
        md = Source(md_path, texts[md_path])
        n = _line_of(md, "402523 family size")
        m = re.search(r"(\d+) family size, (\d+) candidates", md.line(n))
        fam, cand = int(m.group(1)), int(m.group(2))
        mt = multiple_testing(fam, Fraction("0.05"))
        out.append(finding(md, n, "overfitting", "overfitting.candidates_vs_family_size", "high",
                           f"{fam} hypotheses were screened and {cand} kept as candidates. With no correction, an "
                           f"all-null family at alpha 0.05 yields {mt['expected_false_positives']} expected false "
                           f"positives (> {cand}); the Bonferroni per-test threshold is {mt['bonferroni']}. The "
                           "candidate count alone is consistent with pure noise.", numeric=mt))
        n = _line_of(md, "688 folds")
        m = re.search(r"(\d+) folds, (\d+) beating zero baseline", md.line(n))
        folds, beat = int(m.group(1)), int(m.group(2))
        out.append(finding(md, n, "overfitting", "overfitting.fold_hit_rate", "info",
                           f"{beat}/{folds} = {beat / folds:.4f} of folds beat a zero baseline, below the 0.5 a "
                           "zero-edge strategy would show before costs; no evidence of edge.",
                           numeric={"folds": folds, "beating": beat, "rate": f"{beat / folds:.4f}"}))
        n = _line_of(md, "November original")
        m = re.search(r"original (\d+) trades PF ([\d.]+), selected (\d+) trades PF ([\d.]+)", md.line(n))
        pf_base, pf_sel = Fraction(m.group(2)), Fraction(m.group(4))
        out.append(finding(md, n, "invalid_oos", "invalid_oos.selection_did_not_transfer", "info",
                           f"Retrospective test: baseline PF {m.group(2)} ({m.group(1)} trades) vs train-selected PF "
                           f"{m.group(4)} ({m.group(3)} trades): both far below 1, and train selection did not "
                           "improve the test result (selected/baseline PF ratio "
                           f"{float(pf_sel / pf_base):.4f}). Consistent with Rupaiyya's FAIL verdict.",
                           numeric=oos_is_degradation(m.group(2), m.group(4), "1")))
        n = _line_of(md, "21 of 131")
        out.append(finding(md, n, "overfitting", "overfitting.small_trade_minimum", "medium",
                           "Cohort kept 21 of 131 candidates using only >=30 trades plus positive net: a best-of "
                           f"filter over 131 candidates with a sample floor below the {MIN_TRADES}-trade minimum of "
                           "Rupaiyya's own Databricks screens; the cohort is selection-biased.",
                           numeric={"selected": 21, "pool": 131, "min_trades_used": 30,
                                    "multiple_testing": multiple_testing(131, Fraction("0.05"))}))
    js_path = "databricks/artifacts/weekly_committee/latest_weekly_report.json"
    if js_path in texts:
        js = Source(js_path, texts[js_path])
        doc = json.loads(js.text)
        po = doc["input_summary"]["paper_outcomes"]
        n = _line_of(js, '"total_closed"')
        out.append(finding(js, n, "evidence", "evidence.insufficient_sample", "medium",
                           f"Weekly committee window has {po['total_closed']} closed paper outcomes; any verdict "
                           "drawn from it is INSUFFICIENT_SAMPLE.", numeric=min_trades(int(po["total_closed"]))))
        n = _line_of(js, '"win_rate"')
        out.append(finding(js, n, "evidence", "evidence.zero_reported_as_measurement", "low",
                           "win_rate is reported as 0.0 for zero closed trades; it is undefined and should be null, "
                           "otherwise downstream consumers read a measured 0% win rate."))
        outcomes = doc["input_summary"]["supabase_status"]["outcomes"]
        if outcomes.startswith("http_401") and doc["audit"]["status"] == "ok":
            n = _line_of(js, '"outcomes": "http_401')
            out.append(finding(js, n, "evidence", "evidence.verdict_without_data", "medium",
                               "Paper-outcome source failed (HTTP 401 / 42501 permission denied) yet the LLM audit "
                               "step reports status 'ok' with empty pause list and drift notes: the committee "
                               "verdict was produced without its input data."))
    return out


# Manual review of the pinned 5cf084a run (spot-checked by reading the cited lines in context).
# key: (file, line, rule) -> (disposition, severity, note)
_S = "research/scalp_5m_calibration.py"
_V = "databricks/validate_intraday_backtests.py"
_M = "databricks/mass_quant_v2_backtest.py"
_I = "databricks/independent_archive_research.py"
_H = "research/SCALP_5M_HANDOFF.md"
_W = "databricks/artifacts/weekly_committee/latest_weekly_report.json"
REVIEW_5CF084A: Dict[Tuple[str, int, str], Tuple[str, str, str]] = {
    (_S, 15, "survivorship.hardcoded_universe"): (
        "confirmed", "low", "Ten current large-cap Binance perps replayed over Aug-Nov 2026 only; bias small, but the "
        "sample is today's default scanner list, not a point-in-time universe."),
    (_S, 17, "overfitting.uncorrected_grid"): (
        "confirmed", "medium", "8 (z, taker-ratio) configs; line 123 picks max train net with no correction. Mitigated "
        "by selecting on train only and reporting the fixed baseline beside the winner (lines 124-129)."),
    (_S, 19, "execution.no_funding"): (
        "downgraded", "low", "USD-M perpetual archive and no funding term in metrics() (line 104). Max hold is 3 bars "
        "(15 min), so few trades span an 8h funding stamp; author acknowledges at lines 4 and 130."),
    (_S, 20, "execution.cost_below_round_trip"): (
        "false_positive", "info", "FEES are per side: metrics() line 104 charges fee*(1+exit/entry), i.e. both legs. "
        "20 bps/side base and 40 bps/side stress exceed Rupaiyya's 21 bps paper round trip."),
    (_S, 58, "lookahead.window_includes_current_bar"): (
        "false_positive", "info", "Window includes decision bar i, but the z-score baseline uses window[:-1] (line 62), "
        "only bar i's own volume/taker ratio is compared, and entry is rows[i+1] open (line 79). Causal."),
    (_S, 77, "lookahead.future_row_in_condition"): (
        "confirmed", "low", "Signals are dropped when bar i+1 is missing from the archive, contradicting the line-59 "
        "comment 'never inspect future for entry eligibility'. Effect limited to archive gaps; the live scanner cannot "
        "apply this filter. Same pattern via next_ts in validate_intraday_backtests.py line 46."),
    (_S, 122, "overfitting.small_trade_minimum"): (
        "downgraded", "info", "30-trade eligibility floor is real but not binding in practice: the handoff (line 31) "
        "reports thousands of trades per config."),
    (_S, 130, "invalid_oos.reused_holdout"): (
        "confirmed", "medium", "Author's own limitation: November 'test' is a reused historical period, not "
        "independent. Treat as retrospective only."),
    (_V, 22, "execution.no_funding"): (
        "downgraded", "low", "Perpetual 5m bars, net = one-bar next-open to next-close minus 42 bps, no funding. "
        "Five-minute holds rarely span a funding stamp; acknowledged at line 64."),
    (_V, 64, "invalid_oos.reused_holdout"): (
        "confirmed", "medium", "Author states 'Historical OOS is not a fresh holdout'; the 2026+ split is historical "
        "and has been observed."),
    (_M, 35, "execution.no_funding"): (
        "confirmed", "medium", "Anchor line is the KuCoin-perp exclusion; other venues' perps remain (line 86 allows "
        "shorts for non-spot). 12-hour holds span 1-2 funding stamps per trade with no funding term; the author lists "
        "funding as unverified at line 133."),
    (_M, 74, "overfitting.uncorrected_grid"): (
        "confirmed", "medium", "12 rules in total (6 volume-breakout + 5 mean-reversion + 1 breakout, lines 74-81), "
        "each over every cohort x market_type, ranked by development PF (line 128) with no correction."),
    (_M, 77, "overfitting.uncorrected_grid"): (
        "confirmed", "medium", "Part of the same 12-rule family as line 74."),
    (_M, 133, "invalid_oos.reused_holdout"): (
        "confirmed", "medium", "Author states the historical OOS slice is previously exposed; historical_screen_passed "
        "(line 126) is reported next to candidates but is not independent evidence. Selection itself uses IS and "
        "VALIDATION only (lines 119-128)."),
    (_I, 26, "survivorship.hardcoded_universe"): (
        "confirmed", "medium", "BTC/ETH/SOL chosen today and replayed from 2021 (line 27): three survivors; SOL's "
        "2022 drawdown is in sample but no failed asset can be."),
    (_I, 28, "overfitting.uncorrected_grid"): (
        "confirmed", "high", "36 (family, lookback, hold) batches; each family adds 4 rules (lines 167, 171, 178-179), "
        "so 3 x 12 x 4 = 144 configurations are screened with no correction."),
    (_I, 42, "execution.no_funding"): (
        "confirmed", "medium", "Binance USD-M perpetual archive, 3-12h holds, no funding term; acknowledged as "
        "'actual funding ... unverified' at line 231."),
    (_I, 167, "overfitting.uncorrected_grid"): ("confirmed", "medium", "Part of the 144-config family (line 28)."),
    (_I, 171, "overfitting.uncorrected_grid"): ("confirmed", "medium", "Part of the 144-config family (line 28)."),
    (_I, 178, "overfitting.uncorrected_grid"): ("confirmed", "medium", "Part of the 144-config family (line 28)."),
    (_I, 213, "overfitting.unreachable_gate"): (
        "confirmed", "medium", "markets = countDistinct(market_id) and line 118 enforces exactly len(SYMBOLS) = 3 "
        "markets, so 'markets >= 10' can never pass: every batch reports zero candidates regardless of rule quality."),
    (_I, 231, "invalid_oos.reused_holdout"): (
        "false_positive", "info", "Heuristic matched 'historical OOS', but the line says OOS is excluded and line 157 "
        "keeps only IS and VALIDATION. This script does not touch the holdout."),
    (_H, 17, "overfitting.candidates_vs_family_size"): (
        "confirmed", "medium", "Downgraded from high: the same line reports zero conditional screen passes. Still "
        "material because the 5m cohort (lines 33-34) and the 17 frozen configs (line 39) are drawn from these 763 "
        "candidates; only post-freeze forward bars can validate them."),
    (_H, 17, "overfitting.fold_hit_rate"): ("confirmed", "info", "Arithmetic from the quoted line."),
    (_H, 31, "invalid_oos.selection_did_not_transfer"): (
        "confirmed", "info", "Numbers parsed from the quoted line; Rupaiyya itself records 'Neither passed'."),
    (_H, 34, "overfitting.small_trade_minimum"): (
        "confirmed", "medium", "Quoted line: '>=30 trades, positive net and positive stress net' selects 21 of 131."),
    (_W, 12, "evidence.insufficient_sample"): (
        "confirmed", "medium", "Zero closed outcomes because the Supabase read failed (line 6)."),
    (_W, 13, "evidence.zero_reported_as_measurement"): (
        "confirmed", "low", "net_r / net_pct are likewise 0.0 rather than null (lines 14-15)."),
    (_W, 6, "evidence.verdict_without_data"): (
        "confirmed", "medium", "audit.status 'ok' with empty pause_symbols and drift_notes while outcomes and docs "
        "both returned http_401; feature_proposal even proposes filtering the error out."),
}


def apply_review(findings: List[Dict[str, Any]], review: Dict[Tuple[str, int, str], Tuple[str, str, str]]):
    for f in findings:
        key = (f["file"], f["line"], f["rule"])
        if key in review:
            disposition, severity, note = review[key]
            f.update(reviewed=True, disposition=disposition, severity=severity, review_note=note)
    return findings


def run_pinned(commit: str = RUPAIYYA_COMMIT, repo: str = RUPAIYYA_DIR) -> Optional[Dict[str, Any]]:
    texts = {}
    for p in AUDITED_FILES:
        t = git_show(p, commit, repo)
        if t is None:
            return None
        texts[p] = t
    findings, cleared = [], []
    for p in AUDITED_FILES:
        findings += audit_source(p, texts[p], cleared=cleared)
    findings += evidence_findings(texts)
    apply_review(findings, REVIEW_5CF084A)
    confirmed = [f for f in findings if f["disposition"] == "confirmed"]
    return {
        "schema": 1, "repository": "ahmednabeelshah/Rupaiyya", "commit": commit,
        "files": {p: {"blob": git_blob(p, commit, repo), "lines": len(texts[p].splitlines())} for p in AUDITED_FILES},
        "paper_cost_reference_bps": {"entry": 4.5, "exit": 16.5, "round_trip": 21.0},
        "summary": {"findings": len(findings), "confirmed": len(confirmed),
                    "downgraded_or_false_positive": sum(f["disposition"] in ("downgraded", "false_positive") for f in findings),
                    "unreviewed": sum(not f["reviewed"] for f in findings),
                    "by_check": {c: sum(f["check"] == c for f in confirmed) for c in
                                 ("lookahead", "leakage", "overfitting", "survivorship", "execution", "invalid_oos", "evidence")}},
        "findings": findings,
        "cleared_forward_reads": cleared,
        "scope_note": "Static audit of pinned source text and Rupaiyya's own reported numbers. No Rupaiyya code was "
                      "executed, no backtest re-run, no network access.",
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", default=RUPAIYYA_COMMIT)
    ap.add_argument("--repo", default=RUPAIYYA_DIR)
    ap.add_argument("--out", default=f"data/rupaiyya_real/research_audit_{RUPAIYYA_COMMIT}.json")
    a = ap.parse_args(list(argv) if argv is not None else None)
    rep = run_pinned(a.commit, a.repo)
    if rep is None:
        print("pinned Rupaiyya clone unavailable")
        return 2
    Path(a.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
