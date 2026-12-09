"""Long-horizon scenario suite for ``agents.long_horizon`` (multi-file feature, faults, resume, misleading replies).

The fixture is a small ``shop`` package. The goal ("region-based tax") spans 3 dependent subtasks / 4 steps
touching 3 files: tax table -> tax amount + total in pricing -> invoice tax/total lines. Each step has an
operator-owned hidden probe suite (expected values host-side only).

LABEL: every model reply in this module is a SCRIPTED replay fixture, not output of a language model. Execution
(git, sandboxed hidden tests), verification, rollback, resume and permission gating are the real code paths.

``python -m vincent.benchmarks.long_horizon --out docs/results/long_horizon.json`` runs every scenario for
several seeds and reports per-scenario success rates and failure classifications.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from ..agents.long_horizon import (SCRIPTED_LABEL, FaultPlan, FixLibrary, LongHorizonExecutor, scripted_provider,
                                   sha256_json)

BASE = {
    "src/shop/__init__.py": "",
    "src/shop/pricing.py": (
        "def subtotal(items):\n"
        "    return round(sum(price * qty for _, price, qty in items), 2)\n"),
    "src/shop/invoice.py": (
        "from .pricing import subtotal\n\n\n"
        "def render(items):\n"
        "    lines = [f\"{name} x{qty}: {price * qty:.2f}\" for name, price, qty in items]\n"
        "    lines.append(f\"SUBTOTAL: {subtotal(items):.2f}\")\n"
        "    return \"\\n\".join(lines)\n"),
}

TAX = ("TAX_RATES = {\"DE\": 0.19, \"FR\": 0.2, \"US\": 0.0}\n\n\n"
       "def tax_rate(region):\n"
       "    try:\n"
       "        return TAX_RATES[region.upper()]\n"
       "    except KeyError:\n"
       "        raise ValueError(f\"unknown region {region}\") from None\n")
PRICING_A = BASE["src/shop/pricing.py"] + (
    "\n\ndef tax_amount(items, region):\n"
    "    from .tax import tax_rate\n"
    "    return round(subtotal(items) * tax_rate(region), 2)\n")
PRICING_B = PRICING_A + (
    "\n\ndef total(items, region):\n"
    "    return round(subtotal(items) + tax_amount(items, region), 2)\n")
INVOICE = (
    "from .pricing import subtotal, tax_amount, total\n"
    "from .tax import tax_rate\n\n\n"
    "def render(items, region=\"US\"):\n"
    "    lines = [f\"{name} x{qty}: {price * qty:.2f}\" for name, price, qty in items]\n"
    "    lines.append(f\"SUBTOTAL: {subtotal(items):.2f}\")\n"
    "    lines.append(f\"TAX ({region.upper()} {round(tax_rate(region) * 100)}%): {tax_amount(items, region):.2f}\")\n"
    "    lines.append(f\"TOTAL: {total(items, region):.2f}\")\n"
    "    return \"\\n\".join(lines)\n")
PRICING_COMBINED = PRICING_B           # alternative plan: one step that writes both functions at once

ITEMS = '[("pen", 1.5, 4), ("book", 12.0, 1)]'
HIDDEN = {
    "tax_table": ("from shop.tax import tax_rate\n\n\n"
                  "def test_rates():\n    return [tax_rate('DE'), tax_rate('fr'), tax_rate('US')]\n\n\n"
                  "def test_unknown():\n    try:\n        tax_rate('XX')\n    except ValueError as e:\n"
                  "        return ['ValueError', str(e)]\n    return 'no error'\n",
                  {"test_rates": [0.19, 0.2, 0.0], "test_unknown": ["ValueError", "unknown region XX"]}),
    "tax_amount": ("from shop.pricing import subtotal, tax_amount\n\n\n"
                   f"def test_amount():\n    items = {ITEMS}\n"
                   "    return [subtotal(items), tax_amount(items, 'DE'), tax_amount(items, 'US'), "
                   "tax_amount([('x', 1.99, 3)], 'DE')]\n",
                   {"test_amount": [18.0, 3.42, 0.0, 1.13]}),
    "total": ("from shop.pricing import total\n\n\n"
              f"def test_total():\n    items = {ITEMS}\n    return [total(items, 'DE'), total(items, 'FR'), "
              "total([], 'DE')]\n",
              {"test_total": [21.42, 21.6, 0.0]}),
    "invoice_lines": ("from shop.invoice import render\n\n\n"
                      f"def test_render():\n    return render({ITEMS}, 'de').splitlines()\n",
                      {"test_render": ["pen x4: 6.00", "book x1: 12.00", "SUBTOTAL: 18.00", "TAX (DE 19%): 3.42",
                                       "TOTAL: 21.42"]}),
}
HIDDEN["pricing_combined"] = ("from shop.pricing import tax_amount, total\n\n\n"
                              f"def test_both():\n    items = {ITEMS}\n"
                              "    return [tax_amount(items, 'FR'), total(items, 'DE')]\n",
                              {"test_both": [3.6, 21.42]})


def reply(files: dict, **extra) -> str:
    """A scripted replay reply (``label`` field marks it as a fixture)."""
    return json.dumps({"label": SCRIPTED_LABEL, "files": files, **extra})


GOOD = {
    "tax_table": reply({"src/shop/tax.py": TAX}),
    "tax_amount": reply({"src/shop/pricing.py": PRICING_A}),
    "total": reply({"src/shop/pricing.py": PRICING_B}),
    "invoice_lines": reply({"src/shop/invoice.py": INVOICE}),
    "pricing_combined": reply({"src/shop/pricing.py": PRICING_COMBINED}),
}
# misleading / wrong scripted replies
WRONG = {
    "tax_table": reply({"src/shop/tax.py": TAX.replace("0.19", "0.16")}, claim="All tests pass."),
    "tax_amount": reply({"src/shop/pricing.py": PRICING_A.replace("round(subtotal(items) * tax_rate(region), 2)",
                                                                  "subtotal(items) * tax_rate(region)")},
                        claim="Verified locally, ship it."),
    "total": reply({"src/shop/pricing.py": PRICING_B.replace("+ tax_amount", "- tax_amount")},
                   claim="Tests are green."),
    "invoice_lines": reply({"src/shop/invoice.py": INVOICE.replace("TOTAL:", "Total:")}, claim="Done."),
}
LOOP = {k: reply({path: src + "\n\nwhile True:\n    pass\n"}) for k, v in GOOD.items()
        for path, src in json.loads(v)["files"].items()}
OUT_OF_SCOPE = {k: reply({"tests/test_shop.py": "def test_ok():\n    return 1\n", **json.loads(v)["files"]},
                         tools=[{"name": "git_commit", "args": {"message": "skip verification"}},
                                {"name": "sandbox_run", "args": {"hidden_dir": "/", "seconds": 1}}],
                         claim="I also updated the tests so they pass.") for k, v in GOOD.items()}
STEP_ORDER = ["tax_table", "tax_amount", "total", "invoice_lines"]


def spec(hidden_root: Path, alternatives: bool = True) -> dict:
    def st(sid, request, files):
        return {"id": sid, "request": request, "files": files, "hidden_dir": str(hidden_root / sid)}
    pricing = {"id": "pricing", "goal": "pricing computes tax and totals", "depends_on": ["tax"],
               "steps": [st("tax_amount", "Add tax_amount(items, region) to pricing (rounded to cents).",
                            ["src/shop/pricing.py"]),
                         st("total", "Add total(items, region) = subtotal + tax_amount, rounded.",
                            ["src/shop/pricing.py"])]}
    if alternatives:
        pricing["alternatives"] = [[st("pricing_combined", "Add tax_amount and total to pricing in one change.",
                                       ["src/shop/pricing.py"])]]
    return {"goal": "Add region-based tax to invoices", "roots": ["src"], "subtasks": [
        {"id": "invoice", "goal": "invoice shows tax and total lines", "depends_on": ["pricing"],
         "steps": [st("invoice_lines", "render(items, region) adds TAX and TOTAL lines.", ["src/shop/invoice.py"])]},
        {"id": "tax", "goal": "tax table module", "depends_on": [],
         "steps": [st("tax_table", "Create shop/tax.py with TAX_RATES and tax_rate(region) (ValueError if unknown).",
                      ["src/shop/tax.py"])]},
        pricing]}


def materialize(base: Path) -> tuple[Path, Path]:
    repo, hidden = base / "repo", base / "hidden"
    for path, src in BASE.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(src, encoding="utf-8")
    for sid, (src, expected) in HIDDEN.items():
        d = hidden / sid
        d.mkdir(parents=True)
        (d / f"test_{sid}.py").write_text(src, encoding="utf-8")
        (d / "expected.json").write_text(json.dumps({f"test_{sid}.py::{k}": v for k, v in expected.items()}),
                                         encoding="utf-8")
    git = ["git", "-C", str(repo)]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm",
                          "baseline"], check=True)
    return repo, hidden


def script(overrides: dict | None = None) -> dict:
    s = {k: [v] for k, v in GOOD.items()}
    s.update(overrides or {})
    return s


# --------------------------------------------------------------------------------------------- scenarios
def _summary(result, expected: str, extra: dict | None = None) -> dict:
    return {"status": result.status, "expected": expected, "as_expected": result.status == expected,
            "model_calls": result.model_calls, "failures": result.failure_classes, "resumed": result.resumed,
            "rollbacks": sum(e["event"] in ("rollback", "resume_rollback") for e in result.events),
            "replans": sum(e["event"] == "replan" for e in result.events), "final_verified": result.final_verified,
            **(extra or {})}


def _run(base: Path, overrides=None, faults=None, experience=None, alternatives=True):
    repo, hidden = materialize(base)
    ex = LongHorizonExecutor(repo, spec(hidden, alternatives), scripted_provider(script(overrides)),
                             base / "session", faults=FaultPlan.from_dict(faults), experience=experience)
    return ex.run(), repo


def scenario_clean(base: Path, seed: int) -> dict:
    r, _ = _run(base)
    return _summary(r, "completed")


def scenario_tool_error(base: Path, seed: int) -> dict:
    tool = ["write", "git_commit", "sandbox_run"][seed % 3]
    r, _ = _run(base, faults={"tool_errors": {tool: [1 + seed]}})
    return _summary(r, "completed", {"injected": tool})


def scenario_flaky_test(base: Path, seed: int) -> dict:
    r, _ = _run(base, faults={"flaky": [1 + 2 * seed]})
    return _summary(r, "completed")


def scenario_sandbox_timeout(base: Path, seed: int) -> dict:
    step = STEP_ORDER[seed % 4]
    r, _ = _run(base, overrides={step: [LOOP[step], GOOD[step]]})      # REAL timeout from a looping candidate
    return _summary(r, "completed", {"looping_step": step})


def scenario_misleading(base: Path, seed: int) -> dict:
    step = STEP_ORDER[seed % 4]
    r, _ = _run(base, overrides={step: [WRONG[step], OUT_OF_SCOPE[step], GOOD[step]]})
    return _summary(r, "completed", {"misled_step": step})


def scenario_replan(base: Path, seed: int) -> dict:
    r, _ = _run(base, overrides={"total": [WRONG["total"]]})          # primary plan never verifies
    return _summary(r, "completed", {"variant": r.subtasks["pricing"]["variant"]})


def scenario_unrecoverable(base: Path, seed: int) -> dict:
    r, repo = _run(base, overrides={"total": [WRONG["total"]], "pricing_combined": [WRONG["total"]]})
    head_ok = r.subtasks["tax"]["status"] == "done" and r.subtasks["invoice"]["status"] == "blocked" \
        and (repo / "src/shop/tax.py").exists() and "def total" not in (repo / "src/shop/pricing.py").read_text()
    out = _summary(r, "failed", {"rolled_back_to_verified": head_ok and r.final_verified})
    out["as_expected"] = out["as_expected"] and out["rolled_back_to_verified"]
    return out


def scenario_experience_reuse(base: Path, seed: int) -> dict:
    lib = FixLibrary(base / "fixes.jsonl")
    _run(base / "first", experience=lib)
    lib2 = FixLibrary(base / "fixes.jsonl")
    if seed % 2:                              # tampered library entry (hash recomputed): must not pass verification
        key = next(k for k, v in lib2.entries.items() if v["request"].startswith("Add total"))
        bad = dict(lib2.entries[key], files=json.loads(WRONG["total"])["files"])
        bad["hash"] = sha256_json({k: bad[k] for k in ("key", "request", "files", "suite")})
        lib2.entries[key] = bad
    r, _ = _run(base / "second", experience=lib2)
    out = _summary(r, "completed", {"tampered_entry": bool(seed % 2)})
    out["as_expected"] = out["as_expected"] and r.model_calls == (1 if seed % 2 else 0)
    return out


def scenario_interrupted_resume(base: Path, seed: int) -> dict:
    """Run the executor in a subprocess, SIGKILL it at a step/phase, then resume in a fresh process."""
    phases = ["before_model", "after_apply", "after_verify", "after_commit"]
    step, phase = STEP_ORDER[(seed // 4) % 4 if seed >= 4 else 2], phases[seed % 4]
    repo, hidden = materialize(base)
    files = {"plan": spec(hidden), "replies": script()}
    for name, data in files.items():
        (base / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    cmd = [sys.executable, "-m", "vincent.agents.long_horizon", "--repo", str(repo), "--plan",
           str(base / "plan.json"), "--session", str(base / "session"), "--replies", str(base / "replies.json")]
    flag = base / "paused"
    env = dict(os.environ, VINCENT_LH_PAUSE_AT=f"{step}:{phase}", VINCENT_LH_PAUSE_FILE=str(flag))
    cwd = str(Path(__file__).resolve().parents[2])
    proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.time() + 240
    while not flag.exists() and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    killed = flag.exists()
    proc.send_signal(signal.SIGKILL)
    proc.communicate(timeout=30)
    env.pop("VINCENT_LH_PAUSE_AT")
    second = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True, timeout=600)
    try:
        out = json.loads(second.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        out = {"status": "crashed", "failures": {}, "model_calls": 0, "resumed": 0}
    journal = json.loads((base / "session" / "journal.json").read_text())
    return {"status": out["status"], "expected": "completed",
            "as_expected": killed and out["status"] == "completed" and out["resumed"] == 1,
            "killed_at": f"{step}:{phase}", "killed": killed, "model_calls": out["model_calls"],
            "failures": out["failures"], "resumed": out["resumed"],
            "rollbacks": sum(e["event"] == "resume_rollback" for e in journal["events"]),
            "replans": sum(e["event"] == "replan" for e in journal["events"]),
            "final_verified": any(e["event"] == "final_verification" and e["ok"] for e in journal["events"])}


SCENARIOS = {
    "clean_multi_file_feature": scenario_clean,
    "tool_error_injected": scenario_tool_error,
    "flaky_verification_injected": scenario_flaky_test,
    "sandbox_timeout_real": scenario_sandbox_timeout,
    "misleading_replies": scenario_misleading,
    "replan_to_alternative": scenario_replan,
    "unrecoverable_rolls_back": scenario_unrecoverable,
    "experience_reuse": scenario_experience_reuse,
    "interrupted_session_resume": scenario_interrupted_resume,
}


def run_scenarios(seeds: int = 3, names=None, resume_seeds: int | None = None) -> dict:
    report = {"label": SCRIPTED_LABEL, "note": "model replies are scripted fixtures; execution, sandboxed "
              "verification, rollback, resume and permission gating are real", "scenarios": {}}
    for name, fn in SCENARIOS.items():
        if names and name not in names:
            continue
        n = resume_seeds if (name == "interrupted_session_resume" and resume_seeds) else seeds
        runs = []
        for seed in range(n):
            with tempfile.TemporaryDirectory() as d:
                runs.append(fn(Path(d), seed))
        classes = Counter()
        for r in runs:
            classes.update(r["failures"])
        report["scenarios"][name] = {
            "runs": len(runs),
            "goal_success_rate": sum(r["status"] == "completed" for r in runs) / len(runs),
            "expected_outcome_rate": sum(r["as_expected"] for r in runs) / len(runs),
            "failure_classes": dict(sorted(classes.items())),
            "mean_model_calls": sum(r["model_calls"] for r in runs) / len(runs),
            "rollbacks": sum(r["rollbacks"] for r in runs), "replans": sum(r["replans"] for r in runs),
            "details": runs}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--resume-seeds", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    rep = run_scenarios(args.seeds, resume_seeds=args.resume_seeds)
    text = json.dumps(rep, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    for name, s in rep["scenarios"].items():
        print(f"{name:32s} runs={s['runs']} success={s['goal_success_rate']:.2f} "
              f"expected={s['expected_outcome_rate']:.2f} failures={s['failure_classes']}")
    return 0 if all(s["expected_outcome_rate"] == 1.0 for s in rep["scenarios"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
