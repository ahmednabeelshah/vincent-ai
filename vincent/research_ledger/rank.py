"""Bottleneck ranking, mechanism priority (expected gain per compute), stagnation detection and the never-repeat list, all computed from the ledger.

Rules that keep it honest:
* stand-in evidence only ever produces PRIORS; a mechanism has native support only from a native SUPPORTED record.
* a mechanism family is never repeated after two NOT_SUPPORTED records at the same scope with no supported record after them, or when flagged never_repeat.
* priority = shrunk expected gain / cost; cost is the measured cost_s when known, else the catalog estimate. Nothing here submits compute."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

PRIOR_WEIGHT = 0.5          # stand-in gains count half toward a native expectation
SHRINK_N = 2.0              # pseudo observations pulling every estimate toward zero
EXPLORE_PRIOR = 0.02        # optimistic prior gain for a mechanism with no record at all, so unexplored families are tried


def by_mechanism(chain: Sequence[Dict[str, Any]], scope: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for r in chain:
        if scope is None or r["scope"] == scope:
            out.setdefault(r["mechanism"], []).append(r)
    return out


def never_repeat(chain: Sequence[Dict[str, Any]]) -> List[str]:
    banned = set()
    for scope in ("standin", "native"):
        for mech, recs in by_mechanism(chain, scope).items():
            recs = [r for r in recs if not (r.get("baseline") or r.get("infrastructure"))]   # baselines and provider failures are not tested hypotheses
            if any(r.get("never_repeat") for r in recs):
                banned.add(mech)
                continue
            tail = 0
            for r in recs:
                if r["verdict"] == "SUPPORTED":
                    tail = 0
                elif r["verdict"] == "NOT_SUPPORTED":
                    tail += 1
            if tail >= 2:
                banned.add(mech)
    return sorted(banned)


def bottlenecks(chain: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Latest native measurement per bottleneck metric, ranked by distance to its ceiling (1.0 for accuracies) relative to the chance level.
    A metric at chance has headroom 1; a metric with no native measurement is reported as unmeasured and ranks first (measure before optimizing)."""
    latest: Dict[str, Dict[str, Any]] = {}
    for r in chain:
        if r["scope"] == "native" and r.get("value") is not None:
            latest[r["bottleneck"]] = r
    seen = {r["bottleneck"] for r in chain}
    rows = []
    for b in sorted(seen):
        r = latest.get(b)
        if r is None:
            rows.append({"bottleneck": b, "measured": False, "headroom": 1.0, "value": None})
            continue
        chance = r.get("chance") or 0.0
        span = max(1e-9, 1.0 - chance)
        rows.append({"bottleneck": b, "measured": True, "value": r["value"], "chance": chance,
                     "headroom": round(max(0.0, min(1.0, (1.0 - r["value"]) / span)), 4), "source": r["source"]})
    rows.sort(key=lambda x: (x["measured"], -x["headroom"], x["bottleneck"]))
    return rows


def _expected_gain(recs_native: Sequence[Dict[str, Any]], recs_standin: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = [r["gain"] for r in recs_native if r.get("gain") is not None and r["verdict"] in ("SUPPORTED", "NOT_SUPPORTED")]
    s = [r["gain"] for r in recs_standin if r.get("gain") is not None and r["verdict"] in ("SUPPORTED", "NOT_SUPPORTED")]
    if not n and not s:
        return {"expected_gain": EXPLORE_PRIOR, "native_n": 0, "standin_n": 0}
    num = sum(n) + PRIOR_WEIGHT * sum(s)
    den = len(n) + PRIOR_WEIGHT * len(s) + SHRINK_N
    return {"expected_gain": num / den, "native_n": len(n), "standin_n": len(s)}


def priorities(chain: Sequence[Dict[str, Any]], catalog: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """catalog: mechanism -> {family, targets: [bottleneck], est_cost_s}. Returns candidates sorted by expected gain per hour, excluding the never-repeat list
    and mechanisms whose latest native record is PENDING (already running)."""
    banned = set(never_repeat(chain))
    nat, sta = by_mechanism(chain, "native"), by_mechanism(chain, "standin")
    head_rows = {b["bottleneck"]: b for b in bottlenecks(chain)}
    out = []
    for mech, meta in sorted(catalog.items()):
        if mech in banned:
            continue
        if nat.get(mech) and nat[mech][-1]["verdict"] == "PENDING":
            continue
        parent = meta.get("part_of")
        if parent and nat.get(parent) and nat[parent][-1]["verdict"] == "PENDING":
            continue                                   # already inside a running native experiment
        g = _expected_gain(nat.get(mech, []), sta.get(mech, []))
        costs = [r["cost_s"] for r in nat.get(mech, []) + sta.get(mech, []) if r.get("cost_s")]
        cost = (sum(costs) / len(costs)) if costs else float(meta["est_cost_s"])
        room = max([head_rows.get(t, {"headroom": 1.0})["headroom"] for t in meta["targets"]] or [1.0])
        score = g["expected_gain"] * room / max(cost, 1.0) * 3600.0
        out.append({"mechanism": mech, "family": meta["family"], "score_per_hour": round(score, 6), "expected_gain": round(g["expected_gain"], 4),
                    "native_records": g["native_n"], "standin_records": g["standin_n"], "headroom": room, "cost_s": cost,
                    "needs_native_confirmation": g["native_n"] == 0 and g["standin_n"] > 0})
    out.sort(key=lambda x: (-x["score_per_hour"], x["mechanism"]))
    return out


def stagnation(chain: Sequence[Dict[str, Any]], window: int = 3) -> Dict[str, Any]:
    """Stagnant when the last `window` completed native experiments produced no SUPPORTED verdict. Fewer than `window` completed ones: not stagnant, not enough data."""
    done = [r for r in chain if r["scope"] == "native" and not (r.get("baseline") or r.get("infrastructure"))
            and r["verdict"] in ("SUPPORTED", "NOT_SUPPORTED", "INCONCLUSIVE", "FAILED_GATE")]
    last = done[-window:]
    stagnant = len(last) == window and not any(r["verdict"] == "SUPPORTED" for r in last)
    return {"window": window, "completed_native": len(done), "stagnant": stagnant, "explore_new_family": stagnant}
