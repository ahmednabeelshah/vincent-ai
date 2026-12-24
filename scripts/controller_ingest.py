"""Ingest batch results into REPORT.md and STATE.json. Reads a notebook exit payload or a gateway run_status report.
attention = 1 only for a real blocker. A failed, void or inconclusive experiment is a result, not a blocker."""
import json, sys
from pathlib import Path
from vincent.learning_control.controller import render

HYPOTHESIS = {0: "not_tested", 1: "not_tested", 2: "not_tested", 3: "inconclusive", 4: "void", 5: "supported", 6: "rejected"}
NEEDED = {"units_run", "halted", "work_remaining", "fold_verdict", "noise_verdict"}


def result_of(payload):
    if isinstance(payload, dict) and payload.get("reports"):   # a whole run_status response
        payload = payload["reports"][0]
    body = payload.get("report", payload) if isinstance(payload, dict) else {}
    body = body.get("quality_gate", body)
    res = body.get("result") or body.get("metrics") or body
    if not isinstance(res, dict) or not NEEDED <= set(res):
        raise ValueError("unrecognized controller result shape")   # never an empty report
    return res


def attention(res):
    blocked = res.get("blocked_chain") or res.get("blocked_noise")
    return int(bool(res.get("halted") or (blocked and not res.get("work_remaining"))))


def ingest(root: Path):
    files = sorted((root / "results").glob("*.json"), key=lambda p: int(p.stem.split("_")[0]))
    results = {p.stem: result_of(json.loads(p.read_text())) for p in files[-5:]}
    key = files[-1].stem
    res = results[key]
    (root / "REPORT.md").write_text("# Controller report (generated)\n\n" + "".join(
        f"## {k}\n\njob succeeded; folding hypothesis: {HYPOTHESIS.get(v['fold_verdict'], '?')}\n\n{render(v)}\n" for k, v in results.items()))
    state = {"latest": key, "attention": attention(res), **{k: res.get(k) for k in ("work_remaining", "halted", "noise_verdict", "fold_verdict")}}
    (root / "STATE.json").write_text(json.dumps(state, sort_keys=True) + "\n")


if __name__ == "__main__":
    ingest(Path(sys.argv[1]))
