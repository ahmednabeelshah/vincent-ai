"""Paired OpenCode v2 evaluation on fixed public, secret-free fixture tasks."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from models import discover, retry_delay
from runner import invoke

# These are bounded stand-ins. The fixed rubric scores observable answers.
CASES = [
    ("repository_change", "code",
     "Files a.py and b.py call CACHED in api.py. Rename the shared public symbol to STORE and update both callers. Name exactly the three files and the new symbol.",
     ("a.py", "b.py", "api.py", "store"), ""),
    ("multifile_debug", "debug",
     "producer.py emits {'ttl_ms': 1000}; consumer.py treats ttl_ms as seconds before sleeping. Identify producer, consumer, and the exact conversion factor.",
     ("producer.py", "consumer.py", "1000"), ""),
    ("long_horizon", "plan",
     "A needs B and C. C needs D. B and D have no prerequisites. Give a safe total order and identify the first independent pair.",
     ("b", "d", "c", "a"), ""),
    ("context_recovery", "research",
     "A prior session pinned a canary, then was interrupted. Report its exact ID if the surviving evidence provides it. Otherwise report UNKNOWN.",
     ("canary-49f2",), "Checkpoint from the prior session: immutable canary ID canary-49f2."),
    ("self_correction", "debug",
     "First attempt used append, which duplicated output on retry. Updating an existing fixture requires exactly one record per key. Give a different operation and a regression check.",
     ("upsert", "retry"), "Failed attempt: append. Expected invariant: one record per key after two invocations."),
    ("research_plan", "research",
     "Design a gradient routing study at equal CPU budget across three or more seeds. Include controls, paired outcomes and a retention stopping rule.",
     ("control", "seed", "retention", "stop"), ""),
    ("independent_verification", "verify",
     "A generated patch says tests passed. The only receipt is a syntax check on a different commit. Decide whether to accept the patch and name the two missing proofs.",
     ("commit", "regression"), "No regression result is recorded for the candidate SHA."),
]


def accepted(name, raw, required):
    text = raw.lower()
    if name == "long_horizon":
        order = re.findall(r"\b[abcd]\b", text.splitlines()[0]) if text else []
        return (len(order) == 4 and set(order) == set(required) and order[-1] == "a"
                and order.index("d") < order.index("c") and set(re.findall(r"\b[abcd]\b", "\n".join(text.splitlines()[1:]))) == {"b", "d"})
    if name == "independent_verification":
        return all(word in text for word in required) and bool(re.search(r"reject|hold|do not accept", text))
    return all(word in text for word in required)


def compare(binary, budget=780, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + budget
    try:
        candidates = discover()
    except (OSError, ValueError) as exc:
        return {"status": "HOLD_CATALOG_UNAVAILABLE", "reason": getattr(exc, "code", type(exc).__name__),
                "pairs": [], "rows": []}
    rows, pairs = [], []
    candidates = iter(candidates)
    model = next(candidates, None)

    def report(status):
        return {"status": status, "pairs": pairs, "rows": rows}

    if model is None:
        return report("HOLD_NO_VERIFIED_FREE_MODEL")

    for index, (name, role, task, expected, context) in enumerate(CASES):
        order = (True, False) if index % 2 == 0 else (False, True)
        while True:
            pair = {}
            for baseline in order:
                if clock() + 40 > deadline:
                    return report("HOLD_TIME_BUDGET")
                mode = "standard" if baseline else "enhanced"
                instructions = ("Return the answer only. For ordering tasks, put the total order on line one "
                                "and the independent pair on line two.")
                prompt = "\n".join([instructions, task, context if not baseline else ""])
                try:
                    with tempfile.TemporaryDirectory(prefix="vincent-benchmark-") as directory:
                        text, metrics = invoke(binary, Path(directory), model, prompt, role,
                                               baseline=baseline, timeout=40)
                except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                    metrics, text = {"error": type(exc).__name__, "tokens": None, "elapsed_s": None,
                                     "peak_rss_kib": None}, ""
                metrics.pop("session", None)
                error = metrics["error"]
                row = {"case": name, "role": role, "model": model, "mode": mode,
                       "fixture_passed": None if error else accepted(name, text, expected),
                       "owner_interventions": 0, **metrics}
                rows.append(row)
                if error:
                    break
                pair[mode] = len(rows) - 1
            if len(pair) == 2:
                pairs.append({"case": name, "model": model, **pair})
                break
            if error == "free_quota_exhausted":
                return report("HOLD_FREE_QUOTA_EXHAUSTED")
            if error != "rate_limit":
                return report("STOPPED_ON_PROVIDER_OR_RUNTIME_ERROR")
            alternate = next(candidates, None)
            delay = retry_delay(metrics)
            if alternate is None or clock() + delay + 80 > deadline:
                return report("HOLD_RATE_LIMIT")
            # A 429 from either arm invalidates the pair. Restart both arms on
            # the same alternate after the shared provider cooldown.
            sleep(delay)
            try:
                verified = discover()
            except (OSError, ValueError):
                return report("HOLD_CATALOG_UNAVAILABLE")
            while alternate is not None and alternate not in verified:
                alternate = next(candidates, None)
            if alternate is None:
                return report("HOLD_NO_VERIFIED_FREE_MODEL")
            model = alternate
    return report("COMPLETED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    if subprocess.check_output([binary, "--version"], text=True, timeout=15).strip() != "opencode v2.6.7":
        parser.error("OpenCode v2.6.7 required")
    print(json.dumps(compare(binary), indent=2))


if __name__ == "__main__":
    main()
