#!/usr/bin/env python3
"""Bounded, receipt-gated continuation for the existing native V9B research cycle."""
from __future__ import annotations

import argparse
import base64
import json
import os
from datetime import datetime, timezone
import urllib.error
import urllib.request

REPOSITORY = "ahmednabeelshah/vincent-ai"
STATE_BRANCH = "research/vincent-frontier-autonomy-state"
STATE_PATH = "frontier_state/native_v9b_activation.json"
STAGES = ("H-003", "H-004", "H-006")
RELEASE_ID = 484448688
ASSET_COUNT = 6
SEMANTIC_COEFFICIENTS = 617_426_443
NEURAL_BANKS = 27
EXPANSION_BLOCKS = 56
AUTHORIZATION_EXPIRES_UTC = datetime(2026, 12, 31, 18, 30, tzinfo=timezone.utc)
API = "https://api.github.com"


def request(method: str, url: str, token: str, payload: dict | None = None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        raw = response.read()
        return response.status, json.loads(raw) if raw else None


def read_state(token: str):
    url = f"{API}/repos/{REPOSITORY}/contents/{STATE_PATH}?ref={STATE_BRANCH}"
    try:
        _, entry = request("GET", url, token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return json.loads(base64.b64decode(entry["content"]).decode("utf-8"))


def _receipt_integrity_ok(receipt: dict) -> bool:
    return all((
        receipt.get("actual_model") is True,
        receipt.get("asset_sha256_verified") is True,
        receipt.get("checkpoint_inventory_verified") is True,
        receipt.get("checkpoint_writes") == 0,
        receipt.get("model_or_data_published") is False,
        receipt.get("release_id") == RELEASE_ID,
        receipt.get("asset_count") == ASSET_COUNT,
        receipt.get("semantic_coefficients") == SEMANTIC_COEFFICIENTS,
        receipt.get("neural_banks") == NEURAL_BANKS,
        receipt.get("expansion_blocks") == EXPANSION_BLOCKS,
    ))


def _receipt_accepted(receipt: dict, expected_stage: str) -> bool:
    if not isinstance(receipt, dict):
        return False
    if not str(receipt.get("parent_run_id", "")).isdigit():
        return False
    if receipt.get("stage") != expected_stage or not _receipt_integrity_ok(receipt):
        return False
    if expected_stage == "H-003":
        return (
            receipt.get("status") == "BASELINE_MATCH"
            and receipt.get("tested") == 176
            and receipt.get("exact_correct") == 12
            and receipt.get("historical_reference_exact") == 12
        )
    return (
        receipt.get("status") == "ACCEPTED"
        and receipt.get("finite") is True
        and receipt.get("seed_count") == 3
    )


def stage_chain_accepted(state: dict, completed_count: int | None = None) -> bool:
    if not isinstance(state, dict):
        return False
    index = state.get("stage_index") if completed_count is None else completed_count
    receipts = state.get("receipts")
    if type(index) is not int or index < 1 or index > len(STAGES):
        return False
    if not isinstance(receipts, list) or len(receipts) < index:
        return False
    if not all(isinstance(r, dict) for r in receipts):
        return False
    chain = receipts[-index:]
    return all(_receipt_accepted(item, STAGES[i]) for i, item in enumerate(chain))


def next_stage(state: dict | None, parent_run_id: str, *, now: datetime | None = None):
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("continuation_clock_must_be_timezone_aware")
    if now >= AUTHORIZATION_EXPIRES_UTC:
        return None
    if not isinstance(state, dict) or not parent_run_id.isdigit():
        return None
    index = state.get("stage_index")
    if type(index) is not int or index not in (1, 2):
        return None
    if str(state.get("last_parent_run_id", "")) != parent_run_id:
        return None
    if not stage_chain_accepted(state, index):
        return None
    latest = state["receipts"][-1]
    if str(latest.get("parent_run_id", "")) != parent_run_id:
        return None
    return STAGES[index]


def admit(token: str, parent_run_id: str) -> bool:
    return next_stage(read_state(token), parent_run_id) is not None


def dispatch(token: str):
    state = read_state(token)
    if not isinstance(state, dict):
        print("NATIVE_SEQUENCE_NOT_READY")
        return False
    parent_run_id = str(state.get("last_parent_run_id", ""))
    stage = next_stage(state, parent_run_id)
    if stage is None:
        print("NATIVE_SEQUENCE_COMPLETE_OR_NOT_VERIFIED")
        return False
    url = f"{API}/repos/{REPOSITORY}/dispatches"
    status, _ = request(
        "POST", url, token,
        {
            "event_type": "native_v9b_continue",
            "client_payload": {"parent_run_id": parent_run_id},
        },
    )
    if status != 204:
        raise RuntimeError("native_continuation_dispatch_failed")
    print(f"NATIVE_CONTINUATION_DISPATCHED next_stage={stage}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("admit", "dispatch"))
    parser.add_argument("--parent-run-id", default="")
    args = parser.parse_args()
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise SystemExit("GITHUB_TOKEN required")
    if args.mode == "admit":
        allowed = admit(token, args.parent_run_id)
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as stream:
                stream.write("continue=" + ("true" if allowed else "false") + "\n")
        print("NATIVE_CONTINUATION_ADMITTED" if allowed else "NATIVE_CONTINUATION_REJECTED")
    else:
        dispatch(token)


if __name__ == "__main__":
    main()
