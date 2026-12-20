"""Offline throughput scenario estimator. Never grants execution admission."""
import argparse
import json
import math
from pathlib import Path

from q480 import MODEL_REPO, PINNED_REVISION


def assess(receipt, output_tokens, deadline_minutes, resident_bytes=0):
    """Optimistic transfer-only scenario anchored to a complete full-model receipt.

    Assume the observed decode byte volume recurs, and that every byte of the
    optional resident cache is reusable each decode. Prefill is cold and uses
    the recorded (short) prompt, not a prediction for a real coding prompt.
    Effective decode throughput is measured, not a physical cap. Compute,
    setup, disk latency and scheduling overhead are omitted. No result here
    authorizes controller execution, even if an estimate meets the target.
    """
    if (receipt.get("repo"), receipt.get("revision"), receipt.get("stage"), receipt.get("complete")) != (
            MODEL_REPO, PINNED_REVISION, "full", True):
        raise ValueError("complete pinned full-model receipt required")
    if type(output_tokens) is not int or output_tokens < 1:
        raise ValueError("positive integer output-token target required")
    if (isinstance(deadline_minutes, bool) or not isinstance(deadline_minutes, (int, float))
            or not math.isfinite(deadline_minutes) or deadline_minutes <= 0):
        raise ValueError("positive finite deadline required")
    if type(resident_bytes) is not int or resident_bytes < 0:
        raise ValueError("nonnegative integer resident capacity required")

    rows = receipt.get("per_token")
    if not isinstance(rows, list) or len(rows) < 2 or len(receipt.get("generated_token_ids", [])) != len(rows):
        raise ValueError("prefill and decode observations required")
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("step") != i or type(row.get("input_tokens")) is not int:
            raise ValueError("invalid token observation")
        if (row["input_tokens"] < 1 or (i > 1 and row["input_tokens"] != 1)
                or type(row.get("network_bytes")) is not int or row["network_bytes"] <= 0
                or isinstance(row.get("seconds"), bool) or not isinstance(row.get("seconds"), (int, float))
                or not math.isfinite(row["seconds"]) or row["seconds"] <= 0):
            raise ValueError("invalid transfer observation")
    parity = receipt.get("official_module_comparison") or {}
    expected = len(rows) * 62
    if parity.get("layers_compared") != expected or parity.get("layers_bit_identical") != expected:
        raise ValueError("full layer-step parity receipt required")

    prefill = rows[0]["network_bytes"]
    decode = rows[1:]
    # Use observed minimum volume to give the proposed cache the benefit of
    # the doubt; the effective rate is the mean over all measured decode steps.
    active = min(x["network_bytes"] for x in decode)
    rate = sum(x["network_bytes"] for x in decode) / sum(x["seconds"] for x in decode)
    remaining = max(0, active - resident_bytes)
    transfer = prefill + (output_tokens - 1) * remaining
    duration = transfer / rate
    allowance = rate * deadline_minutes * 60
    if allowance < prefill:
        max_tokens = 0
    elif remaining == 0:
        max_tokens = None  # transfer alone cannot bound decode count
    else:
        max_tokens = 1 + math.floor((allowance - prefill) / remaining)
    return {
        "evidence_run_id": receipt.get("env", {}).get("github_run_id"),
        "prompt_tokens": rows[0]["input_tokens"],
        "observed_generated_tokens": len(rows),
        "projected_output_tokens": output_tokens,
        "deadline_minutes": deadline_minutes,
        "resident_bytes_assumed_per_decode": resident_bytes,
        "min_observed_decode_bytes": active,
        "effective_decode_bytes_per_second": rate,
        "cold_prefill_bytes": prefill,
        "optimistic_remaining_decode_bytes": remaining,
        "projected_transfer_bytes": transfer,
        "projected_transfer_seconds": duration,
        "required_transfer_bytes_per_second": transfer / (deadline_minutes * 60),
        "optimistic_max_generated_tokens": max_tokens,
        "scenario_meets_transfer_deadline": duration <= deadline_minutes * 60,
        "controller_admission": "BLOCKED_NO_REALISTIC_CODING_CYCLE_EVIDENCE",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--deadline-minutes", type=float, required=True)
    parser.add_argument("--resident-mib", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(assess(json.loads(args.receipt.read_text()), args.output_tokens,
                            args.deadline_minutes, args.resident_mib << 20), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
