"""Explicit rejection of unsupported profitability claims.

``evaluate(claim)`` returns ``ACCEPT`` / ``REJECT`` / ``INSUFFICIENT`` with *every* reason. Reasons have a class:

* ``reject``        the evidence contradicts the claim or the claim is methodologically invalid: the metric shows no
                    profit, the source itself reports failure, costs omitted, funding omitted on a perpetual held
                    across a funding settlement, OOS reused for selection, multiple-testing-adjusted p > alpha,
                    deflated Sharpe not significant.
* ``insufficient``  a required element is missing: no OOS, effective n below the minimum, too short / single-regime
                    window, trial count or dispersion not reported, track record shorter than MinTRL.
* ``note``          context that does not change the verdict.

Verdict: any ``reject`` -> REJECT; else any ``insufficient`` -> INSUFFICIENT; else ACCEPT.

:func:`audit_real_evidence` applies this to Rupaiyya's real evidence. Every input number is read from a file at run
time (JSON path or file:line) and listed with its reference; nothing is typed in by hand.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..research_audit import MIN_TRADES, RUPAIYYA_COMMIT, RUPAIYYA_DIR, git_show
from . import artifacts, stats

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "rupaiyya_real"
RECON = DATA / "reconciliation_20261209.json"
EXPORT = DATA / "paper_export_20261209.txt"
MANIFEST = DATA / "paper_export_20261209.manifest.json"
OUT = DATA / "claims_audit_20261209.json"
HANDOFF = "research/SCALP_5M_HANDOFF.md"
SIMULATOR = "paper_trade_simulator.py"

POLICY = {
    "alpha": "0.05",
    "min_effective_n": MIN_TRADES,          # Rupaiyya's own Databricks screens require >= 100 trades (research_audit)
    "min_period_days": 90,                  # Vincent policy: a quarter, so a window spans more than one regime
    "min_regimes": 2,
    "funding_interval_hours": 8,            # standard perpetual funding cadence (Binance/OKX/Bitget USDT-M default)
    "multiple_testing": "Bonferroni on the best-of-trials one-sided p (Sidak reported alongside)",
    "dsr_variance": "null sampling variance 1/(n_eff - 1) unless the cross-trial variance is reported",
}
PROFIT_THRESHOLD = {"profit_factor": 1, "fold_beat_rate": Fraction(1, 2)}   # others: > 0


@dataclass
class Claim:
    id: str
    statement: str
    metric: str
    value: Optional[float] = None
    n: Optional[int] = None
    trials: Optional[int] = None
    effective_n: Optional[float] = None
    costs_included: Optional[bool] = None
    funding_included: Optional[bool] = None
    oos: Optional[bool] = None
    period_days: Optional[float] = None
    regimes: Optional[int] = None
    instrument: Optional[str] = None            # "perpetual" | "spot" | None (not stated)
    horizon_hours: Optional[float] = None       # longest holding period
    p_value: Optional[float] = None             # one-sided, unadjusted
    t_stat: Optional[float] = None
    sr: Optional[float] = None                  # per-period Sharpe
    skew: float = 0.0
    kurtosis: float = 3.0
    oos_reused: Optional[bool] = None
    source_verdict: Optional[str] = None        # the source's own statement that the claim failed
    inputs: List[Dict[str, Any]] = field(default_factory=list)   # [{name, value, ref}]
    notes: List[str] = field(default_factory=list)


def _r(code: str, cls: str, detail: str) -> Dict[str, str]:
    return {"code": code, "class": cls, "detail": detail}


def evaluate(c: Claim, policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pol = dict(POLICY, **(policy or {}))
    alpha = Fraction(str(pol["alpha"]))
    reasons: List[Dict[str, str]] = []
    computed: Dict[str, Any] = {}

    # --- does the metric show a profit at all
    if c.value is None:
        reasons.append(_r("NO_METRIC", "insufficient", f"no {c.metric} value is reported, so profitability cannot be judged"))
    else:
        thr = PROFIT_THRESHOLD.get(c.metric, 0)
        if Fraction(str(c.value)) <= thr:
            reasons.append(_r("NOT_PROFITABLE", "reject", f"{c.metric} = {c.value} <= {thr}: the evidence shows no profit"))
    if c.source_verdict:
        reasons.append(_r("SOURCE_REPORTS_FAILURE", "reject", c.source_verdict))

    # --- costs and funding
    if c.costs_included is False:
        reasons.append(_r("COSTS_OMITTED", "reject", "returns are gross of trading costs"))
    elif c.costs_included is None:
        reasons.append(_r("COSTS_UNSTATED", "insufficient", "whether costs are included is not stated"))
    if c.instrument == "perpetual":
        if c.funding_included is False:
            if c.horizon_hours is not None and c.horizon_hours >= pol["funding_interval_hours"]:
                reasons.append(_r("FUNDING_OMITTED", "reject", f"perpetual positions held up to {c.horizon_hours:g} h span "
                                  f"funding settlements (every {pol['funding_interval_hours']} h) but funding is omitted"))
            else:
                reasons.append(_r("FUNDING_OMITTED", "insufficient", "perpetual returns omit funding; positions crossing a "
                                  "settlement are misstated" + ("" if c.horizon_hours is None else
                                                                f" (longest hold {c.horizon_hours:g} h)")))
        elif c.funding_included is None:
            reasons.append(_r("FUNDING_UNSTATED", "insufficient", "perpetual instrument; funding treatment not stated"))
    elif c.funding_included is False:
        reasons.append(_r("FUNDING_OMITTED", "insufficient", "funding omitted and the instrument type is not stated"))
    elif c.instrument is None and c.funding_included is None:
        reasons.append(_r("FUNDING_UNSTATED", "note", "instrument and funding treatment not stated"))

    # --- out of sample
    if c.oos_reused:
        reasons.append(_r("OOS_REUSED", "reject", "the hold-out informed selection: it is no longer out of sample"))
    if c.oos is False:
        reasons.append(_r("NO_OOS", "insufficient", "no out-of-sample evidence"))
    elif c.oos is None:
        reasons.append(_r("OOS_UNSTATED", "insufficient", "out-of-sample status not stated"))

    # --- sample size
    neff = c.effective_n if c.effective_n is not None else c.n
    computed["n_eff_used"] = neff
    if neff is None:
        reasons.append(_r("NO_SAMPLE_SIZE", "insufficient", "sample size not reported"))
    else:
        if c.effective_n is None:
            reasons.append(_r("NEFF_UNASSESSED", "note", f"dependence not assessed; using n = {c.n}"))
        if neff < pol["min_effective_n"]:
            reasons.append(_r("NEFF_BELOW_MIN", "insufficient",
                              f"effective n {neff:g} < minimum {pol['min_effective_n']}"))

    # --- window
    if c.period_days is None:
        reasons.append(_r("PERIOD_UNSTATED", "insufficient", "evaluation period not stated"))
    elif c.period_days < pol["min_period_days"]:
        reasons.append(_r("SHORT_WINDOW", "insufficient", f"window {c.period_days:g} days < {pol['min_period_days']} days"))
    if c.regimes is not None and c.regimes < pol["min_regimes"]:
        reasons.append(_r("SINGLE_REGIME", "insufficient", f"{c.regimes} market regime(s) in the window"))

    # --- significance after multiple testing
    if c.trials is None:
        reasons.append(_r("TRIALS_UNSTATED", "insufficient", "number of configurations tried is not stated"))
    trials = c.trials or 1
    sr = c.sr
    t = c.t_stat if c.t_stat is not None else (sr * math.sqrt(c.n) if sr is not None and c.n else None)
    p = c.p_value
    if p is None and t is not None:
        p = stats.one_sided_p_from_t(t)["p_one_sided"]
    if p is None:
        reasons.append(_r("NO_SIGNIFICANCE", "insufficient", "no p-value, t-statistic or dispersion reported"))
    else:
        bonf = min(1.0, trials * p)
        sidak = 1 - (1 - p) ** trials
        computed.update({"p_one_sided": p, "p_bonferroni": bonf, "p_sidak": sidak, "trials_used": trials})
        if bonf > float(alpha):
            reasons.append(_r("NOT_SIGNIFICANT_AFTER_MT", "reject",
                              f"one-sided p {p:.4g} x {trials} trials = {bonf:.4g} > alpha {float(alpha)}"))
    if sr is None and t is not None and c.n:
        sr = t / math.sqrt(c.n)
    if sr is not None and neff is not None and neff >= 3:
        d = stats.deflated_sharpe(sr, int(math.floor(neff)), trials, c.skew, c.kurtosis)
        computed["deflated_sharpe"] = {k: d[k] for k in ("sr", "n", "trials", "sr0", "excess_sr", "dsr", "var_trials_source")}
        if d["dsr"] < 1 - float(alpha):
            reasons.append(_r("DSR_NOT_SIGNIFICANT", "reject",
                              f"deflated Sharpe probability {d['dsr']:.4g} < {1 - float(alpha)} (SR {sr:.4g} vs expected "
                              f"max under the null {d['sr0']:.4g}; excess {d['excess_sr']:.4g}"
                              + ("; deflated excess Sharpe <= 0" if d["excess_sr"] <= 0 else "") + ")"))
        trl = stats.min_track_record_length(sr, c.skew, c.kurtosis, d["sr0"], float(alpha))
        computed["min_track_record"] = trl["min_trl"] if math.isfinite(trl["min_trl"]) else "infinite"
        if not math.isfinite(trl["min_trl"]) or neff < trl["min_trl"]:
            reasons.append(_r("TRACK_RECORD_TOO_SHORT", "insufficient",
                              f"n_eff {neff:g} < minimum track record length "
                              + (f"{trl['min_trl']:.1f}" if math.isfinite(trl["min_trl"]) else "(infinite: SR <= SR0)")))
    classes = {x["class"] for x in reasons}
    verdict = "REJECT" if "reject" in classes else "INSUFFICIENT" if "insufficient" in classes else "ACCEPT"
    return {"id": c.id, "statement": c.statement, "verdict": verdict, "reasons": reasons, "computed": computed,
            "claim": {k: v for k, v in asdict(c).items() if k not in ("inputs", "notes", "id", "statement")},
            "inputs": c.inputs, "notes": c.notes}


def required_sr(n: int, trials: int, alpha: float = 0.05) -> float:
    """Smallest per-period SR whose DSR reaches 1 - alpha with n periods and `trials` trials (normal returns)."""
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if stats.deflated_sharpe(mid, n, trials)["dsr"] < 1 - alpha:
            lo = mid
        else:
            hi = mid
    return hi


# ============================================================================================ real evidence
def _jget(d: Any, path: str) -> Any:
    cur = d
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path.lstrip("$.")):
        cur = cur[int(part[1:-1])] if part.startswith("[") else cur[part]
    return cur


class Ref:
    """Collects input numbers with their references."""

    def __init__(self):
        self.items: List[Dict[str, Any]] = []

    def add(self, name: str, value: Any, ref: str, quote: Optional[str] = None) -> Any:
        item = {"name": name, "value": value, "ref": ref}
        if quote is not None:
            item["quote"] = quote
        self.items.append(item)
        return value

    def take(self) -> List[Dict[str, Any]]:
        out, self.items = self.items, []
        return out


def _line(text: str, needle: str) -> int:
    hits = [i for i, l in enumerate(text.splitlines(), 1) if needle in l]
    if len(hits) != 1:
        raise LookupError(f"{needle!r} found on {len(hits)} lines")
    return hits[0]


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def handoff_inputs(text: str, ref: Ref) -> Dict[str, Any]:
    """Numbers stated in research/SCALP_5M_HANDOFF.md, each located by its exact line and parsed from it."""
    out: Dict[str, Any] = {}
    lines = text.splitlines()

    def grab(name: str, needle: str, pattern: str, conv=_num):
        ln = _line(text, needle)
        m = re.search(pattern, lines[ln - 1])
        if not m:
            raise LookupError(f"{pattern!r} not on line {ln}")
        v = conv(m.group(1))
        out[name] = v
        ref.add(name, v, f"{HANDOFF}:{ln}@{RUPAIYYA_COMMIT}", lines[ln - 1])
        return v

    grab("family_size", "Engine batch01", r"(\d+) family size", int)
    grab("candidates", "Engine batch01", r"(\d+) candidates", int)
    grab("batch01_screen_passes", "Engine batch01", r"(zero) conditional screen passes", lambda s: 0)
    grab("batch03_snapshots", "Engine batch01", r"Batch03: (\d+) snapshots", int)
    grab("batch03_folds", "Engine batch01", r"(\d+) folds", int)
    grab("batch03_beating_zero", "Engine batch01", r"(\d+) beating zero baseline", int)
    grab("calibration_configs", "Historical calibration pilot", r"fixed (\d+) configurations", int)
    grab("nov_original_trades", "November original", r"November original (\d+) trades", int)
    grab("nov_original_pf", "November original", r"November original \d+ trades PF ([\d.]+)")
    grab("nov_selected_trades", "November original", r"selected (\d+) trades", int)
    grab("nov_selected_pf", "November original", r"selected \d+ trades PF ([\d.]+)")
    grab("cost_bps_per_side", "November original", r"at (\d+) bps per side", int)
    grab("cohort_size", "Provisional retrospective cohort", r"cohort: (\d+) of \d+", int)
    grab("cohort_pool_5m", "Provisional retrospective cohort", r"cohort: \d+ of (\d+)", int)
    grab("cohort_min_trades", "Provisional retrospective cohort", r">=(\d+) trades", int)
    grab("spot_5m_binance", "Five-minute candidates span", r"(\d+) Binance spot", int)
    grab("perp_5m_binance", "Five-minute candidates span", r"(\d+) Binance perpetual", int)
    out["_lines"] = {k: _line(text, n) for k, n in (("batch", "Engine batch01"), ("pilot", "Historical calibration pilot"),
                                                     ("nov", "November original"),
                                                     ("cohort", "Provisional retrospective cohort"),
                                                     ("venues", "Five-minute candidates span"),
                                                     ("gates", "Broader research must include"))}
    return out


def paper_ledger_series():
    """Per-trade realized R of the 232 verified closed paper trades in close-time order, their decision batches
    and holding hours (vincent.quant.supervision on the md5-pinned export)."""
    from ..supervision import attribution, execution
    from ..supervision.ingest import load_export_file
    from ..supervision.snapshot import load_snapshot
    snap = load_snapshot(load_export_file(str(EXPORT), str(MANIFEST)))
    trades = attribution.eligible(execution.analyze(snap), snap)["trades"]
    holds = []
    for t in trades:
        key = tuple(t["ref"].split("/"))
        ev = snap.events.get(key, {})
        if "entry" in ev:
            holds.append((t["closed_ms"] - ev["entry"].at_ms) / 3.6e6)
    return trades, holds


def evidence_trust(handoff_text: str) -> List[Dict[str, Any]]:
    """Which artifacts behind the evidence are verified (trusted) and which are not."""
    out = []
    blob = EXPORT.read_bytes()
    man = json.loads(MANIFEST.read_text())
    md5 = hashlib.md5(blob).hexdigest()
    out.append({"artifact": str(EXPORT.relative_to(ROOT)), "claimed": f"md5 {man['md5']} ({MANIFEST.relative_to(ROOT)}#$.md5)",
                "computed": f"md5 {md5}", "trusted": md5 == man["md5"],
                "reasons": [] if md5 == man["md5"] else ["digest_mismatch"]})
    pub = artifacts.mcp_git_show("lib/publishing.js")
    if pub is not None:
        plans = artifacts.auto_plans(pub)
        for nb in ("research/frozen_spot_forward_mcp.ipynb", "research/secondary_checkpoint_pilot.ipynb"):
            text = artifacts.mcp_git_show(nb)
            v = artifacts.verify_against_auto_plans(text, pub) if text is not None else artifacts.Verification(
                False, ["unverifiable: notebook not readable"])
            out.append({"artifact": f"rupaiyya-mcp:{nb}@{artifacts.MCP_COMMIT}", "claimed": "pinned in lib/publishing.js AUTO_PLANS",
                        "computed": f"notebook_sha {v.details.get('notebook_sha')}",
                        "matches": [f"lib/publishing.js:{m['line']} ({m['account']}/{m['kind']})" for m in v.details.get("matches", [])],
                        "trusted": v.ok, "reasons": v.reasons})
        matched = {o["computed"].split()[-1] for o in out[1:]}
        for p in plans:
            if p["notebook_sha"] not in matched:
                out.append({"artifact": f"AUTO_PLANS {p['account']}/{p['kind']} research_id {p['research_id']}",
                            "claimed": f"notebook_sha {p['notebook_sha']} (lib/publishing.js:{p['line']})",
                            "computed": None, "trusted": False,
                            "reasons": ["unverifiable: no notebook in the clone hashes to this digest"]})
    for needle, name in (("master_research_v3/shortlist.json", "master_research_v3/shortlist.json"),
                         ("Cohort SHA256", "provisional 5m cohort JSON")):
        ln = _line(handoff_text, needle)
        m = re.search(r"SHA256 ([a-f0-9]{64})", handoff_text.splitlines()[ln - 1])
        v = artifacts.verify_artifact_digest(None, m.group(1))
        out.append({"artifact": name, "claimed": f"sha256 {m.group(1)} ({HANDOFF}:{ln})", "computed": None,
                    "trusted": v.ok, "reasons": v.reasons})
    return out


def audit_real_evidence() -> Dict[str, Any]:
    recon = json.loads(RECON.read_text())
    rp = str(RECON.relative_to(ROOT))
    handoff = git_show(HANDOFF)
    sim = git_show(SIMULATOR)
    if handoff is None or sim is None:
        raise RuntimeError(f"pinned Rupaiyya sources not readable at {RUPAIYYA_DIR}@{RUPAIYYA_COMMIT}")
    ref = Ref()
    claims: List[Claim] = []

    def J(path: str, name: Optional[str] = None) -> Any:
        return ref.add(name or path[2:], _jget(recon, path), f"{rp}#{path}")

    # ---------------------------------------------------------------- 1. composite counterfactual outcomes
    rows = J("$.paper_composite_outcomes.rows")
    decisions = J("$.paper_composite_outcomes.decisions")
    venues = J("$.paper_composite_outcomes.venues")
    horizons = J("$.paper_composite_outcomes.horizons_h")
    span = J("$.paper_composite_outcomes.entry_bar_span_s")
    J("$.paper_composite_outcomes.lookahead_check")
    J("$.paper_composite_outcomes.funding_included")
    funding_txt = J("$.paper_composite_outcomes.funding")
    regime_txt = J("$.paper_composite_outcomes.statistical_findings[0]")
    replica_txt = J("$.paper_composite_outcomes.statistical_findings[1]")
    drift_txt = J("$.paper_composite_outcomes.statistical_findings[2]")
    cost_txt = J("$.paper_composite_outcomes.implied_half_cost")
    period_days = (span[1] - span[0]) / 86400
    hourly_bars = (span[1] - span[0]) // 3600 + 1
    claims.append(Claim(
        "composite_outcomes_edge", "Rupaiyya composite paper-counterfactual outcomes demonstrate a tradable edge",
        "mean_net_return", None, n=rows, trials=None, effective_n=hourly_bars, costs_included=True,
        funding_included=False, oos=False, period_days=period_days, regimes=1, instrument="perpetual",
        horizon_hours=max(horizons), inputs=ref.take(),
        notes=[f"{rows} rows are {decisions} decisions replicated over {len(venues)} venues x {len(horizons)} horizons: "
               f"cluster n_eff <= {decisions} decisions ({replica_txt!r}).",
               f"Entry bars span {span[1] - span[0]} s = {period_days:g} day: at most {hourly_bars} distinct hourly entry "
               f"bars, and decisions sharing an entry hour share its market move ({drift_txt!r}); n_eff used = {hourly_bars}.",
               "No aggregate net return is reported in the reconciliation; the only performance statement is the "
               "negative long drift quoted above.", f"Funding: {funding_txt!r}.", f"Costs: {cost_txt!r}.",
               f"Regime: {regime_txt!r}."]))

    # ---------------------------------------------------------------- 2. OKX 5m shadow outcomes
    n_okx = J("$.okx_5m_shadow_outcomes.rows")
    net = float(J("$.okx_5m_shadow_outcomes.mean_net_return"))
    gross = float(J("$.okx_5m_shadow_outcomes.mean_gross_return"))
    wins = J("$.okx_5m_shadow_outcomes.wins")
    J("$.okx_5m_shadow_outcomes.round_trip_cost")
    J("$.okx_5m_shadow_outcomes.funding_included")
    hz = J("$.okx_5m_shadow_outcomes.horizon_ms")
    J("$.okx_5m_shadow_outcomes.mode")
    claims.append(Claim(
        "okx_5m_shadow_edge", "The OKX five-minute shadow strategy is profitable after costs", "mean_net_return", net,
        n=n_okx, trials=None, costs_included=True, funding_included=False, oos=None, period_days=None,
        instrument=None, horizon_hours=hz / 3.6e6, inputs=ref.take(),
        notes=[f"Mean gross return {gross} is negative before costs; win rate {wins}/{n_okx} = {wins / n_okx:.4f}.",
               "No dispersion is reported, so no t-statistic can be formed; the sign of the mean already rejects.",
               "Shadow outcomes are recorded after decisions, but whether the rule was fixed before this window is not "
               "stated: OOS status left unstated."]))

    # ---------------------------------------------------------------- 3. paper ledger (232 trades)
    trades, holds = paper_ledger_series()
    rs = [t["r"] for t in trades]
    batches = [t["ref"].split("/")[0].split("_")[3] for t in trades]
    man = json.loads(MANIFEST.read_text())
    src = f"{EXPORT.relative_to(ROOT)} (md5 {man['md5']}) via vincent.quant.supervision"
    mom = stats.moments(rs)
    n_pl = ref.add("trades", len(rs), src)
    mean_r = ref.add("expectancy_r", float(sum(rs, Fraction(0)) / len(rs)), src)
    _ln = _line((ROOT / "HANDOFF.md").read_text(), "232 trades, expectancy −0.3074 R (t = ")      # located by content, not a fixed line
    ref.add("expectancy_r_reported", "-0.3074", f"HANDOFF.md:{_ln} (vincent-ai)")
    ref.add("t_stat_reported", "-3.864", "tests/test_quant_supervision_real.py:89 (vincent-ai)")
    J("$.paper_ledger.closed")
    acf = stats.neff_autocorr([float(r) for r in rs], "geyer")
    acf_b = stats.neff_autocorr([float(r) for r in rs], "bartlett")
    cl = stats.neff_clusters(batches, [float(r) for r in rs])
    nw = stats.newey_west_se(rs)
    bb = stats.block_bootstrap_ci([float(r) for r in rs], block=None, B=4000, seed=20261209)
    period_pl = (max(t["closed_ms"] for t in trades) - min(t["closed_ms"] for t in trades)) / 86_400_000
    ref.add("decision_batches", cl["clusters"], src + " (signal_id batch timestamp)")
    ref.add("period_days", period_pl, src + " (first to last close)")
    ref.add("max_hold_hours", max(holds), src + " (entry event to close)")
    ln_cost = _line(sim, "cost = ENTRY_COST + EXIT_COST")
    ln_net = _line(sim, "net = gross - cost")
    ln_fut = _line(sim, 'quote.get("market_type") != "FUTURES"')
    for ln in (ln_cost, ln_net, ln_fut):
        ref.add("simulator_source", None, f"{SIMULATOR}:{ln}@{RUPAIYYA_COMMIT}", sim.splitlines()[ln - 1].strip())
    neff_pl = min(cl["n_eff_design"], acf["n_eff"])
    claims.append(Claim(
        "paper_ledger_edge", "Rupaiyya's paper trades (232 closed) have positive expectancy", "expectancy_r", mean_r,
        n=n_pl, trials=None, effective_n=neff_pl, costs_included=True, funding_included=False, oos=True,
        period_days=period_pl, instrument="perpetual", horizon_hours=max(holds), t_stat=mom["t"], sr=mom["sr"],
        skew=mom["skew"], kurtosis=mom["kurtosis"], inputs=ref.take(),
        notes=[f"Expectancy recomputed exactly from the export: {mean_r:.6f} R (reported -0.3074 R), t = {mom['t']:.4f} "
               f"(reported -3.864).",
               f"Dependence: {cl['clusters']} decision batches (ICC {cl['icc']:.4f}, design effect "
               f"{cl['design_effect']:.3f} -> n_eff {cl['n_eff_design']:.1f}); serial (Geyer) n_eff {acf['n_eff']:.1f}, "
               f"Bartlett n_eff {acf_b['n_eff']:.1f}; n_eff used = {neff_pl:.1f}.",
               f"Newey-West SE of the mean {nw['se_hac']:.5f} R (lags {nw['lags']}), HAC t {nw['t_hac']:.3f}; circular "
               f"block bootstrap 95% CI [{bb['ci'][0]:.4f}, {bb['ci'][1]:.4f}] R (block {bb['block']}, B {bb['B']}, "
               f"seed {bb['seed']}).",
               "The simulator charges fees only (net = gross - cost) and fills on FUTURES quotes: funding is not modelled.",
               "Paper fills are forward in time (OOS w.r.t. rule design), but the CONFIRMED fill defect (fills at/through "
               "stop) makes the ledger unreliable as performance evidence either way."],
    ))
    paper_stats = {"geyer": acf, "bartlett": acf_b, "clusters": cl, "newey_west": nw, "block_bootstrap": bb,
                   "moments": mom}

    # ---------------------------------------------------------------- 4-7. SCALP_5M_HANDOFF.md
    h = handoff_inputs(handoff, ref)
    hl = h.pop("_lines")
    inputs_h = ref.take()

    def pick(*names):
        return [x for x in inputs_h if x["name"] in names]

    bt = stats.bonferroni_threshold("0.05", h["family_size"])
    emax = stats.expected_max_normal_approx(h["family_size"])
    claims.append(Claim(
        "engine_batch01_candidates", f"The {h['candidates']} engine-batch01 candidates are profitable strategies",
        "net_return", None, n=None, trials=h["family_size"], costs_included=None, oos=False, period_days=None,
        source_verdict=f"the handoff itself reports zero conditional screen passes ({HANDOFF}:{hl['batch']})",
        inputs=pick("family_size", "candidates", "batch01_screen_passes"),
        notes=[f"Family of {h['family_size']} tests: Bonferroni per-test threshold 0.05/{h['family_size']} = "
               f"{bt['threshold_float']:.4g} (one-sided z {bt['critical_z_one_sided']:.3f}); {float(Fraction(bt['expected_false_positives'])):g} "
               f"false positives expected at a per-test alpha of 0.05 if every configuration were worthless.",
               f"{h['candidates']}/{h['family_size']} = {h['candidates'] / h['family_size']:.4%} of the family became "
               "candidates; the screening rule and per-candidate p-values are not reported, so this rate cannot be "
               "distinguished from noise.",
               f"Expected maximum of {h['family_size']} null Sharpe z-scores = {emax:.3f}: a selected per-period SR must "
               f"exceed {emax:.3f}/sqrt(n-1) merely to match the luckiest worthless configuration.",
               f"The handoff warns: 'Do not reinterpret exploratory results as independent validation.' "
               f"({HANDOFF}:{hl['batch']})"]))
    beat = Fraction(h["batch03_beating_zero"], h["batch03_folds"])
    tail = stats.binomial_upper_tail(h["batch03_beating_zero"], h["batch03_folds"], Fraction(1, 2))
    claims.append(Claim(
        "engine_batch03_folds", f"{h['batch03_beating_zero']} of {h['batch03_folds']} batch03 folds beating a zero baseline "
        "is evidence of an edge", "fold_beat_rate", float(beat), n=h["batch03_folds"], trials=None,
        effective_n=h["batch03_snapshots"], costs_included=None, oos=False, period_days=None,
        inputs=pick("batch03_snapshots", "batch03_folds", "batch03_beating_zero"),
        notes=[f"Beat rate {beat} = {float(beat):.4f}: {h['batch03_folds'] - h['batch03_beating_zero']} folds did not beat "
               "doing nothing.",
               f"Exact P(X >= {h['batch03_beating_zero']} | Bin({h['batch03_folds']}, 1/2)) = 1 - {float(1 - tail):.3g}: even the "
               "most lenient coin-flip null is not exceeded.",
               f"{h['batch03_folds']} folds come from {h['batch03_snapshots']} snapshots: folds sharing a snapshot are "
               f"dependent, so n_eff <= {h['batch03_snapshots']}."]))
    claims.append(Claim(
        "calibration_pilot_november", "The historical five-minute calibration pilot is profitable out of sample",
        "profit_factor", h["nov_original_pf"], n=h["nov_original_trades"], trials=h["calibration_configs"],
        costs_included=True, oos=True, period_days=30, regimes=None, instrument=None,
        inputs=pick("calibration_configs", "nov_original_trades", "nov_original_pf", "nov_selected_trades",
                    "nov_selected_pf", "cost_bps_per_side"),
        notes=[f"Selected subset: {h['nov_selected_trades']} trades, PF {h['nov_selected_pf']} - also far below 1.",
               f"November is the retrospective test month of an Aug/Sep train, Oct validation design "
               f"({HANDOFF}:{hl['pilot']}); 30 days = calendar length of November.",
               f"Costs {h['cost_bps_per_side']} bps per side are included ({HANDOFF}:{hl['nov']})."]))
    rq = required_sr(h["cohort_min_trades"], h["family_size"])
    claims.append(Claim(
        "provisional_5m_cohort", f"The {h['cohort_size']} provisional five-minute candidates (positive net and stress net) "
        "are profitable", "net_return", None, n=h["cohort_min_trades"], trials=h["family_size"], costs_included=True,
        funding_included=None, oos=False, period_days=None, instrument="spot",
        inputs=pick("cohort_size", "cohort_pool_5m", "cohort_min_trades", "family_size", "spot_5m_binance",
                    "perp_5m_binance"),
        notes=[f"Only the sign of net return is reported (>0); n is the cohort's minimum of {h['cohort_min_trades']} "
               "trades per candidate.",
               f"Selected post hoc: {h['cohort_size']} of {h['cohort_pool_5m']} five-minute candidates drawn from the "
               f"{h['family_size']}-configuration family; the handoff calls it 'Provisional retrospective' with zero "
               f"independently verified candidates ({HANDOFF}:{hl['cohort']}).",
               f"With {h['cohort_min_trades']} trades and {h['family_size']} trials, a per-trade Sharpe of at least "
               f"{rq:.3f} would be needed for a deflated Sharpe probability of 0.95 (normal returns).",
               f"Instrument: mostly spot ({h['spot_5m_binance']} Binance spot ...) with {h['perp_5m_binance']} Binance "
               f"perpetual candidate ({HANDOFF}:{hl['venues']}); funding is irrelevant for spot."]))

    results = [evaluate(c) for c in claims]
    trust = evidence_trust(handoff)
    return {
        "audit": "claims_audit", "date": "2026-12-09", "policy": POLICY,
        "sources": {"reconciliation": rp, "paper_export": str(EXPORT.relative_to(ROOT)),
                    "rupaiyya": f"{RUPAIYYA_DIR}@{RUPAIYYA_COMMIT}", "rupaiyya_mcp": f"{artifacts.MCP_REPO}@{artifacts.MCP_COMMIT}"},
        "verdicts": {r["id"]: r["verdict"] for r in results},
        "claims": results,
        "paper_ledger_statistics": paper_stats,
        "evidence_trust": trust,
        "boundary": "advisory only; Vincent audits Rupaiyya evidence and never re-runs discovery or backtests",
    }


def _jsonable(x: Any) -> Any:
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def main(argv: Optional[Sequence[str]] = None) -> int:
    report = _jsonable(audit_real_evidence())
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    for k, v in report["verdicts"].items():
        print(f"{v:13s} {k}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
