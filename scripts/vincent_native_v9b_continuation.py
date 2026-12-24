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
PROGRESS_PATH = "frontier_state/native_v9b_progress.json"
PROGRESS_SCHEMA = "vincent-native-v9b-progress-v1"
HYP_PROGRESS_SCHEMA = "vincent-native-v9b-hyp-progress-v1"
FOLD_PROGRESS_SCHEMA = "vincent-native-v9b-fold-progress-v1"
MAX_RESUME_ATTEMPTS = 12
STAGES = ("H-003", "H-004", "H-006", "H-007")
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


def _read_json_file(path: str, token: str):
    url = f"{API}/repos/{REPOSITORY}/contents/{path}?ref={STATE_BRANCH}"
    try:
        _, entry = request("GET", url, token)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return json.loads(base64.b64decode(entry["content"]).decode("utf-8"))


def read_state(token: str):
    return _read_json_file(STATE_PATH, token)


def read_progress(token: str):
    return _read_json_file(PROGRESS_PATH, token)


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
    if expected_stage == "H-007":
        accuracy = receipt.get("accuracy")
        baseline_accuracy = receipt.get("baseline_accuracy")
        return (
            receipt.get("status") == "ACCEPTED"
            and receipt.get("tested") == 50
            and receipt.get("finite") is True
            and receipt.get("model_state_unchanged") is True
            and receipt.get("checkpoint_writes") == 0
            and isinstance(accuracy, dict)
            and isinstance(baseline_accuracy, dict)
            and accuracy.get("tested") == 50
            and baseline_accuracy.get("tested") == 50
            and accuracy.get("exact") == baseline_accuracy.get("exact")
            and receipt.get("greedy_token_agreement") == 1.0
            and receipt.get("token_positions_agreement") == 1.0
            and isinstance(receipt.get("max_absolute_logit_error"), (int, float))
            and receipt["max_absolute_logit_error"] <= 1e-3
            and isinstance(receipt.get("max_relative_logit_error"), (int, float))
            and receipt["max_relative_logit_error"] <= 1e-3
            and isinstance(receipt.get("relative_l2_logit_error"), (int, float))
            and receipt["relative_l2_logit_error"] <= 1e-3
            and isinstance(receipt.get("kl_divergence_mean"), (int, float))
            and receipt["kl_divergence_mean"] <= 1e-4
            and isinstance(receipt.get("total_variation_mean"), (int, float))
            and receipt["total_variation_mean"] <= 1e-3
            and receipt.get("fallback_count") == 0
            and isinstance(receipt.get("speedup_vs_unfolded_fp32"), (int, float))
            and receipt["speedup_vs_unfolded_fp32"] >= 1.5
            and isinstance(receipt.get("speedup_vs_existing_engine"), (int, float))
            and receipt["speedup_vs_existing_engine"] >= 1.0
            and receipt.get("selected_candidate") in ("bridge_fold_fp32", "bridge_fold_fp32_lvpa")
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
    if type(index) is not int or index not in (1, 2, 3):
        return None
    if str(state.get("last_parent_run_id", "")) != parent_run_id:
        return None
    if not stage_chain_accepted(state, index):
        return None
    latest = state["receipts"][-1]
    if str(latest.get("parent_run_id", "")) != parent_run_id:
        return None
    return STAGES[index]


def resumable_h003(progress: dict | None, parent_run_id: str, *, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("continuation_clock_must_be_timezone_aware")
    if now >= AUTHORIZATION_EXPIRES_UTC:
        return False
    if not isinstance(progress, dict) or not parent_run_id.isdigit():
        return False
    if progress.get("schema") != PROGRESS_SCHEMA:
        return False
    if progress.get("status") != "PARTIAL_PROGRESS_SAVED":
        return False
    if progress.get("stage") != "H-003":
        return False
    if progress.get("release_id") != RELEASE_ID:
        return False
    if progress.get("checkpoint_writes") != 0 or progress.get("model_or_data_published") is not False:
        return False
    if progress.get("tested") != 176:
        return False
    completed = progress.get("completed_count")
    attempts = progress.get("resume_attempts")
    if type(completed) is not int or not (0 < completed < 176):
        return False
    if type(attempts) is not int or not (0 <= attempts < MAX_RESUME_ATTEMPTS):
        return False
    if str(progress.get("last_parent_run_id", "")) != parent_run_id:
        return False
    return True


def resumable_hypothesis(
    progress: dict | None,
    stage: str,
    parent_run_id: str,
    *,
    now: datetime | None = None,
) -> bool:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("continuation_clock_must_be_timezone_aware")
    if now >= AUTHORIZATION_EXPIRES_UTC:
        return False
    if not isinstance(progress, dict) or not parent_run_id.isdigit():
        return False
    if progress.get("schema") != HYP_PROGRESS_SCHEMA:
        return False
    if progress.get("status") != "PARTIAL_PROGRESS_SAVED":
        return False
    if stage not in ("H-004", "H-006") or progress.get("stage") != stage:
        return False
    if progress.get("release_id") != RELEASE_ID:
        return False
    if progress.get("checkpoint_writes") != 0 or progress.get("model_or_data_published") is not False:
        return False
    completed = progress.get("completed_count")
    attempts = progress.get("resume_attempts")
    if type(completed) is not int or not (0 < completed < 3):
        return False
    if type(attempts) is not int or not (0 <= attempts < MAX_RESUME_ATTEMPTS):
        return False
    if str(progress.get("last_parent_run_id", "")) != parent_run_id:
        return False
    return True


def resumable_fold(progress: dict | None, parent_run_id: str, *, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("continuation_clock_must_be_timezone_aware")
    if now >= AUTHORIZATION_EXPIRES_UTC:
        return False
    if not isinstance(progress, dict) or not parent_run_id.isdigit():
        return False
    if progress.get("schema") != FOLD_PROGRESS_SCHEMA or progress.get("status") != "PARTIAL_PROGRESS_SAVED":
        return False
    if progress.get("stage") != "H-007" or progress.get("release_id") != RELEASE_ID:
        return False
    if progress.get("tested") != 50 or progress.get("chunk_size") != 5:
        return False
    if progress.get("checkpoint_writes") != 0 or progress.get("model_or_data_published") is not False:
        return False
    if str(progress.get("last_parent_run_id", "")) != parent_run_id:
        return False
    completed, cursor, attempts = (
        progress.get("completed_count"), progress.get("resume_cursor"), progress.get("resume_attempts")
    )
    if type(completed) is not int or type(cursor) is not int or completed != cursor or not (0 <= completed < 50):
        return False
    if type(attempts) is not int or not (0 <= attempts < MAX_RESUME_ATTEMPTS):
        return False
    chunks = progress.get("chunks")
    if not isinstance(chunks, list):
        return False
    total = 0
    for chunk in chunks:
        if not isinstance(chunk, dict) or chunk.get("start") != total:
            return False
        count = chunk.get("count")
        if type(count) is not int or not (1 <= count <= 5):
            return False
        total += count
    if total != completed:
        return False
    for key in ("panel_sha256", "script_sha256", "fold_source_sha256", "fold_driver_sha256"):
        value = progress.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            return False
    return True


def next_action(
    state: dict | None,
    progress: dict | None,
    parent_run_id: str,
    *,
    now: datetime | None = None,
):
    if isinstance(state, dict) and state.get("stage_index") == 3 and stage_chain_accepted(state, 3):
        if isinstance(progress, dict) and progress.get("schema") == FOLD_PROGRESS_SCHEMA:
            fold_parent = str(progress.get("last_parent_run_id", ""))
            if (fold_parent.isdigit()
                    and fold_parent != str(state.get("last_parent_run_id", ""))
                    and resumable_fold(progress, fold_parent, now=now)):
                return "H-007-RESUME"
            if progress.get("status") == "PARTIAL_PROGRESS_SAVED":
                return None
    stage = next_stage(state, parent_run_id, now=now)
    if stage is not None:
        return stage
    if isinstance(state, dict):
        idx = state.get("stage_index", 0)
        if idx in (0, 1) and not (idx == 1 and stage_chain_accepted(state, 1)):
            if resumable_h003(progress, parent_run_id, now=now):
                return "H-003-RESUME"
        if idx in (1, 2) and stage_chain_accepted(state, idx):
            target = STAGES[idx]
            if resumable_hypothesis(progress, target, parent_run_id, now=now):
                return f"{target}-RESUME"
    elif state is None and resumable_h003(progress, parent_run_id, now=now):
        return "H-003-RESUME"
    return None


def should_admit_native_continuation(parent_jobs: dict[str, str]) -> bool:
    """Admit native continuation even if unrelated external-coding-* jobs failed.

    Fails closed if native-specific jobs (cycle, native-continuation-admission)
    failed or were cancelled.
    """
    for native_job in ("cycle", "native-continuation-admission"):
        conclusion = parent_jobs.get(native_job)
        if conclusion in ("failure", "cancelled", "timed_out"):
            return False
    return parent_jobs.get("cycle") == "success" or parent_jobs.get("native-continuation-admission") == "success"


def admit(token: str, parent_run_id: str) -> bool:
    return next_action(read_state(token), read_progress(token), parent_run_id) is not None


def dispatch(token: str):
    state = read_state(token)
    progress = read_progress(token)
    parent_run_id = ""
    if isinstance(state, dict):
        parent_run_id = str(state.get("last_parent_run_id", ""))
    action = next_action(state, progress, parent_run_id) if parent_run_id else None
    if action is None and isinstance(progress, dict):
        prog_parent = str(progress.get("last_parent_run_id", ""))
        if prog_parent.isdigit():
            action = next_action(state, progress, prog_parent)
            if action in ("H-003-RESUME", "H-007-RESUME"):
                parent_run_id = prog_parent
    if action is None:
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
    print(f"NATIVE_CONTINUATION_DISPATCHED next_stage={action}")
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
