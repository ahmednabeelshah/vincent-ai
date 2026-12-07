"""Evaluate saved coding outputs and prepare execution-backed SFT data on a Linux CPU runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

from vincent.code_checks import check_reply, load_contract
from vincent.datafactory import train_guard

MAX_LINE = 256 * 1024


def records(path: Path, *, on_invalid=None):
    """Read bounded JSONL rows; optionally quarantine malformed rows by line number."""
    def invalid(number, reason):
        if on_invalid is None:
            raise ValueError(f"Invalid candidate row {number}: {reason}")
        on_invalid(number, reason)

    with path.open("rb") as stream:
        number = 0
        while line := stream.readline(MAX_LINE + 1):
            number += 1
            if len(line) > MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_LINE + 1)
                invalid(number, "Row exceeds size limit")
                continue
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
                prompt, response = row.get("prompt"), row.get("response")
                source = row.get("source", train_guard.DEFAULT_SOURCE)
                if not all(isinstance(value, str) and value.strip() for value in (prompt, response)):
                    raise ValueError
                if not isinstance(source, str) or not 0 < len(source) <= 64:
                    raise ValueError
                prompt.encode("utf-8")
                response.encode("utf-8")
            except (ValueError, UnicodeError, RecursionError):
                invalid(number, "Malformed JSON or invalid prompt/response")
                continue
            yield prompt, response, source


def prepare(candidates: Path, output_dir: Path, *, references: list | None = None):
    """Preflight every observed response against server-owned cases and split by prompt hash.

    Then dedup within each split, refuse train/holdout leakage and overlap with the adversarial
    suite or public benchmark fixtures (``references``; defaults to both), record row-level
    licence provenance and write a dataset card with file hashes.
    """
    groups = {"train": [], "holdout": []}
    counts = Counter()
    results = []
    seen = set()

    def invalid(number, reason):
        counts["invalid"] += 1
        results.append({"line": number, "status": "invalid", "detail": reason})

    for prompt, response, source in records(candidates, on_invalid=invalid):
        prompt_id = hashlib.sha256(prompt.encode()).hexdigest()
        response_id = hashlib.sha256(response.encode()).hexdigest()
        pair = (prompt_id, response_id)
        if pair in seen:
            continue
        seen.add(pair)
        start = time.monotonic()
        contract = load_contract(prompt)
        outcome = check_reply(response, contract, 10)
        counts[outcome.status] += 1
        results.append({"prompt_sha256": prompt_id, "response_sha256": response_id,
                        "suite": outcome.suite, "status": outcome.status,
                        "detail": outcome.detail, "elapsed_ms": round((time.monotonic() - start) * 1000, 2)})
        if outcome.status == "passed":
            groups[train_guard.split_of(prompt)].append(
                {"prompt": prompt, "response": response, "suite": outcome.suite, "source": source})

    duplicates = 0
    for split in groups:
        groups[split], dropped = train_guard.dedup_rows(groups[split])
        duplicates += dropped
    if references is None:
        references = train_guard.reference_texts()
    contamination = train_guard.contamination(groups["train"], groups["holdout"], references)
    provenance = train_guard.provenance(groups["train"] + groups["holdout"], strict=False)
    report = {"unique_candidates": len(seen), "statuses": dict(counts),
              "rows": {split: len(rows) for split, rows in groups.items()},
              "near_duplicates_dropped": duplicates, "contamination_clean": contamination["clean"],
              "contamination_counts": contamination["counts"],
              "ready_for_training": bool(groups["train"] and groups["holdout"] and not counts["skipped"]
                                         and not counts["invalid"] and contamination["clean"])}
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in {"results": results, **groups}.items():
        with (output_dir / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    card = train_guard.dataset_card(output_dir, report=report, contamination_result=contamination,
                                    provenance_result=provenance)
    (output_dir / "dataset_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    benchmark = sub.add_parser("prepare", help="Prepare and benchmark existing candidate outputs")
    benchmark.add_argument("--candidates", type=Path, required=True)
    benchmark.add_argument("--contracts", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    plan = sub.add_parser("plan", help="Run the existing Vincent SFT job in dry-run mode")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        os.environ["VINCENT_CODE_CONTRACTS"] = str(args.contracts)
        result = prepare(args.candidates, args.output)
        print(json.dumps(result, indent=2))
        return 0 if result["ready_for_training"] else 1

    prepared = args.prepared
    report = json.loads((prepared / "report.json").read_text(encoding="utf-8"))
    if report.get("ready_for_training") is not True:
        parser.error("Prepared results do not meet the execution and split requirements")
    import yaml
    from vincent.training.jobs import run_sft

    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["data"] = str(prepared / "train.jsonl")
    config["strict_license"] = True
    result = run_sft(config, dry_run=True)
    print(json.dumps(result, indent=2))
    return 1 if result["license"]["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
