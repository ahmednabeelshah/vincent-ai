"""Automatic parameter expansion trigger for native 1B cycle.

Plateau rule (all must hold):
- >= MIN_RECORDS recorded cycles with dev_ce values
- mean dev_ce improvement over last WINDOW cycles < THRESHOLD (absolute)
- forgetting_count == 0 in all last WINDOW cycles (gate passing)
- cooldown: >= COOLDOWN records since last expansion
On trigger: grow expansion stack by adding reasoning blocks (existing
V7ReasoningCapacityStack shape params via build path next cycle: runner
persists expansion_config {d_reason,d_ff,num_blocks} in state; next cycle
builds with num_blocks+STEP). Zero-gate init keeps parity (new blocks
gated at 0), so no quality compromise. Fail-open: any error -> no expand.
"""
from typing import Any, Dict, List

MIN_RECORDS = 24          # ~6 hours of 15-min cycles minimum evidence
WINDOW = 12               # last 3 hours
THRESHOLD = 0.002         # mean dev_ce improvement per cycle below this = plateau
COOLDOWN = 96             # >=24h between expansions
BLOCK_STEP = 4            # reasoning blocks added per expansion
MAX_BLOCKS = 256


def _dev_ce(rec: Dict[str, Any]):
    for k in ("dev_ce_after", "dev_ce", "final_dev_ce"):
        v = rec.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _forgetting(rec: Dict[str, Any]):
    for k in ("forgetting_count", "last_forgetting_count", "retention_after"):
        v = rec.get(k)
        if isinstance(v, dict):
            v = v.get("forgetting_count")
        if isinstance(v, (int, float)):
            return int(v)
    return None


def expansion_decision(records: List[Dict[str, Any]],
                       expansion_config: Dict[str, Any]) -> Dict[str, Any]:
    """Return receipt-ready decision dict; never raises."""
    try:
        ces = [c for c in (_dev_ce(r) for r in records) if c is not None]
        last_exp = int(expansion_config.get("last_expansion_record", -10**9))
        cur_blocks = int(expansion_config.get("num_blocks", 0))
        base = {"triggered": False, "records": len(records),
                "dev_ce_points": len(ces), "window": WINDOW,
                "threshold": THRESHOLD, "current_num_blocks": cur_blocks}
        if len(ces) < MIN_RECORDS:
            return {**base, "reason": "insufficient_records"}
        if len(records) - last_exp < COOLDOWN:
            return {**base, "reason": "cooldown"}
        recent = ces[-WINDOW:]
        improvement = (recent[0] - recent[-1]) / max(1, len(recent) - 1)
        forg = [_forgetting(r) for r in records[-WINDOW:]]
        gate_ok = all(f == 0 for f in forg if f is not None) and any(
            f is not None for f in forg)
        base.update({"mean_dev_ce_improvement_per_cycle": improvement,
                     "forgetting_gate_ok": gate_ok,
                     "dev_ce_recent_first": recent[0],
                     "dev_ce_recent_last": recent[-1]})
        if not gate_ok:
            return {**base, "reason": "forgetting_gate_not_passing"}
        if improvement >= THRESHOLD:
            return {**base, "reason": "still_improving"}
        if cur_blocks + BLOCK_STEP > MAX_BLOCKS:
            return {**base, "reason": "max_blocks_reached"}
        new_cfg = dict(expansion_config)
        new_cfg["num_blocks"] = cur_blocks + BLOCK_STEP
        new_cfg["last_expansion_record"] = len(records)
        new_cfg["expansions_total"] = int(
            expansion_config.get("expansions_total", 0)) + 1
        return {**base, "triggered": True, "reason": "plateau",
                "new_num_blocks": new_cfg["num_blocks"],
                "expansion_config": new_cfg}
    except Exception as exc:  # fail-open
        return {"triggered": False, "reason": f"error:{type(exc).__name__}:{exc}"}
