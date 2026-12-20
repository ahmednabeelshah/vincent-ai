"""Fail-closed native coding evaluation manifests and externally signed scorecards.

This module never executes generated code or loads model/checkpoint bytes. It
binds task inventories and paired baseline/candidate receipts from an external,
network-isolated evaluator. Contract fixtures are not benchmark results.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

SCHEMA = "vincent-native-coding-campaign-v1"
RECEIPT_SCHEMA = "vincent-native-coding-receipt-v1"
CORE_LANGUAGES = ("python", "javascript", "typescript", "sql")
LANGUAGES = frozenset(CORE_LANGUAGES + ("java", "go", "rust", "cpp", "csharp"))
SPLITS = frozenset(("train", "development", "acceptance", "retention"))
TASK_TYPES = frozenset(("algorithmic", "mathematical", "logical", "debugging",
                        "repair", "secure_code", "sql"))
ADMISSION_FIELDS = frozenset(("actual_native", "dataset_admitted", "custody_admitted",
                              "trust_roots_provisioned", "sandbox_attested",
                              "owner_authorized", "free_cpu", "source_reviewed"))
TASK_FIELDS = frozenset(("task_id", "item_sha256", "prompt_sha256",
                         "source_sha256", "language", "task_type", "split"))
RECEIPT_FIELDS = frozenset(("schema", "campaign_sha256", "task_id", "item_sha256",
                            "source_sha256", "language", "task_type", "split",
                            "seed", "attempt", "checkpoint_sha256",
                            "runner_image_sha256", "evaluator_id",
                            "native_forward_passes", "tool_calls",
                            "delegated_model_calls", "agent_orchestration_calls",
                            "cpu_ms", "token_count", "peak_memory_bytes",
                            "compute_budget_cpu_ms", "compute_budget_tokens",
                            "functional_correct", "reasoning_correct",
                            "repair_success", "retention_passed",
                            "security_critical_findings", "pass_at_k"))
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _sha(value, pattern=HEX64):
    return type(value) is str and bool(pattern.fullmatch(value))


def _int(value, low=0, high=2**63-1):
    return type(value) is int and low <= value <= high


def _bool(value):
    return type(value) is bool


def _hold(reason):
    return {
        "status": "HOLD",
        "reason": reason,
        "promotion_allowed": False,
        "scientific_improvement_claim_allowed": False,
    }


def _validate_task(row):
    if type(row) is not dict or set(row) != TASK_FIELDS:
        raise ValueError("CODING_TASK_SCHEMA_INVALID")
    if (type(row["task_id"]) is not str or not 1 <= len(row["task_id"]) <= 160
            or any(ord(ch) < 33 or ord(ch) == 127 for ch in row["task_id"])):
        raise ValueError("CODING_TASK_ID_INVALID")
    if not all(_sha(row[k]) for k in ("item_sha256", "prompt_sha256", "source_sha256")):
        raise ValueError("CODING_TASK_DIGEST_INVALID")
    if (type(row["language"]) is not str or row["language"] not in LANGUAGES
            or type(row["task_type"]) is not str or row["task_type"] not in TASK_TYPES):
        raise ValueError("CODING_TASK_CATEGORY_INVALID")
    if type(row["split"]) is not str or row["split"] not in SPLITS:
        raise ValueError("CODING_TASK_SPLIT_INVALID")
    return dict(row)


def build_coding_campaign(*, source_commit, parent_checkpoint_sha256,
                          candidate_checkpoint_sha256, tokenizer_sha256,
                          dataset_manifest_sha256, contamination_report_sha256,
                          runner_image_sha256, evaluator_id, seeds, tasks,
                          limits, admission):
    """Bind a private-free task manifest and all execution prerequisites.

    The builder does not make a campaign executable. It only records whether
    external admission evidence has been supplied; signed receipts are still
    required from the independent evaluator.
    """
    if not _sha(source_commit, HEX40):
        raise ValueError("CODING_SOURCE_COMMIT_INVALID")
    for value in (parent_checkpoint_sha256, candidate_checkpoint_sha256,
                  tokenizer_sha256, dataset_manifest_sha256,
                  contamination_report_sha256, runner_image_sha256):
        if not _sha(value):
            raise ValueError("CODING_CAMPAIGN_DIGEST_INVALID")
    if parent_checkpoint_sha256 == candidate_checkpoint_sha256:
        raise ValueError("CODING_PARENT_CANDIDATE_IDENTICAL")
    if type(evaluator_id) is not str or not 1 <= len(evaluator_id) <= 160:
        raise ValueError("CODING_EVALUATOR_ID_INVALID")
    if (type(seeds) not in (list, tuple) or len(seeds) < 3
            or any(not _int(seed, 0, 2**32-1) for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("CODING_REPLICATION_SEEDS_INVALID")
    if type(limits) is not dict or set(limits) != {
        "max_cpu_ms", "max_tokens", "max_memory_bytes", "compute_tolerance_bp"
    }:
        raise ValueError("CODING_RESOURCE_LIMITS_INVALID")
    if (not _int(limits["max_cpu_ms"], 1, 24*60*60*1000)
            or not _int(limits["max_tokens"], 1, 2**31-1)
            or not _int(limits["max_memory_bytes"], 1, 2**50)
            or not _int(limits["compute_tolerance_bp"], 0, 2000)):
        raise ValueError("CODING_RESOURCE_LIMITS_INVALID")
    if type(admission) is not dict or set(admission) != ADMISSION_FIELDS or any(
        not _bool(admission[k]) for k in ADMISSION_FIELDS
    ):
        raise ValueError("CODING_ADMISSION_SCHEMA_INVALID")

    if type(tasks) not in (list, tuple) or not 1 <= len(tasks) <= 10000:
        raise ValueError("CODING_TASK_INVENTORY_INVALID")
    checked = [_validate_task(row) for row in tasks]
    ids, items, prompts, sources = set(), set(), set(), set()
    by_split = {split: [] for split in SPLITS}
    for row in checked:
        task_id, item, prompt, source = (row["task_id"], row["item_sha256"],
                                         row["prompt_sha256"], row["source_sha256"])
        if task_id in ids or item in items or prompt in prompts or source in sources:
            raise ValueError("CODING_TASK_CONTAMINATION_OR_DUPLICATE")
        ids.add(task_id)
        items.add(item)
        prompts.add(prompt)
        sources.add(source)
        by_split[row["split"]].append(row)
    if any(not by_split[split] for split in SPLITS):
        raise ValueError("CODING_REQUIRED_SPLIT_EMPTY")
    acceptance_languages = {row["language"] for row in by_split["acceptance"]}
    if not set(CORE_LANGUAGES).issubset(acceptance_languages):
        raise ValueError("CODING_CORE_LANGUAGE_COVERAGE_MISSING")

    body = {
        "schema": SCHEMA,
        "source_commit": source_commit,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "candidate_checkpoint_sha256": candidate_checkpoint_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "contamination_report_sha256": contamination_report_sha256,
        "runner_image_sha256": runner_image_sha256,
        "evaluator_id": evaluator_id,
        "seeds": list(seeds),
        "core_languages": list(CORE_LANGUAGES),
        "tasks": checked,
        "task_inventory_sha256": digest(checked),
        "limits": dict(limits),
        "admission": dict(admission),
    }
    manifest_sha = digest(body)
    return {
        **body,
        "manifest_sha256": manifest_sha,
        "status": "PREPARED" if all(admission.values()) else "HOLD",
        "execution_allowed": False,
        "receipt_review_allowed": False,
        "promotion_allowed": False,
    }


def _manifest_body(manifest):
    return {
        key: value for key, value in manifest.items()
        if key not in {"manifest_sha256", "status", "execution_allowed",
                       "receipt_review_allowed", "promotion_allowed",
                       "admission_signature"}
    }


def authorize_coding_campaign(manifest, signature, *, verify_admission):
    """Verify an external owner/governance signature over the exact pinned campaign."""
    if (type(manifest) is not dict or manifest.get("schema") != SCHEMA
            or manifest.get("status") != "PREPARED"
            or manifest.get("execution_allowed") is not False
            or manifest.get("receipt_review_allowed") is not False
            or not all(manifest.get("admission", {}).get(k) is True for k in ADMISSION_FIELDS)
            or digest(_manifest_body(manifest)) != manifest.get("manifest_sha256")
            or type(signature) is not str or not signature or len(signature) > 8192
            or not callable(verify_admission)):
        raise ValueError("CODING_CAMPAIGN_ADMISSION_HOLD")
    try:
        approved = verify_admission(canonical(_manifest_body(manifest)), signature)
    except Exception:
        approved = False
    if approved is not True:
        raise ValueError("CODING_CAMPAIGN_ADMISSION_SIGNATURE_INVALID")
    return {
        **manifest,
        "status": "ADMISSION_EVIDENCE_COMPLETE",
        "receipt_review_allowed": True,
        "admission_signature": signature,
    }


def _receipt_payload(wrapper, manifest, task_map, expected_checkpoint,
                     receipt_verifier):
    if type(wrapper) is not dict or set(wrapper) != {"payload", "signature"}:
        raise ValueError("CODING_RECEIPT_WRAPPER_INVALID")
    payload, signature = wrapper["payload"], wrapper["signature"]
    if type(payload) is not dict or set(payload) != RECEIPT_FIELDS:
        raise ValueError("CODING_RECEIPT_SCHEMA_INVALID")
    if payload["schema"] != RECEIPT_SCHEMA:
        raise ValueError("CODING_RECEIPT_SCHEMA_INVALID")
    if (type(signature) is not str or not signature or len(signature) > 8192
            or receipt_verifier is None):
        raise ValueError("CODING_RECEIPT_VERIFIER_UNAVAILABLE")
    try:
        verified = receipt_verifier(canonical(payload), signature)
    except Exception:
        verified = False
    if verified is not True:
        raise ValueError("CODING_RECEIPT_SIGNATURE_INVALID")

    task = task_map.get(payload["task_id"])
    if task is None:
        raise ValueError("CODING_RECEIPT_TASK_UNKNOWN")
    bindings = {
        "campaign_sha256": manifest["manifest_sha256"],
        "item_sha256": task["item_sha256"],
        "source_sha256": task["source_sha256"],
        "language": task["language"],
        "task_type": task["task_type"],
        "split": task["split"],
        "checkpoint_sha256": expected_checkpoint,
        "runner_image_sha256": manifest["runner_image_sha256"],
        "evaluator_id": manifest["evaluator_id"],
    }
    if any(payload[k] != v for k, v in bindings.items()):
        raise ValueError("CODING_RECEIPT_BINDING_MISMATCH")
    if (not _int(payload["seed"], 0, 2**32-1) or payload["seed"] not in manifest["seeds"]
            or not _int(payload["attempt"], 0, 1000)):
        raise ValueError("CODING_RECEIPT_REPLICATE_INVALID")
    if (not _int(payload["native_forward_passes"], 1)
            or any(not _int(payload[k], 0, 0) for k in (
                "tool_calls", "delegated_model_calls", "agent_orchestration_calls"
            ))):
        raise ValueError("CODING_RECEIPT_NOT_NATIVE_ONLY")
    for field, cap in (("cpu_ms", manifest["limits"]["max_cpu_ms"]),
                       ("token_count", manifest["limits"]["max_tokens"]),
                       ("peak_memory_bytes", manifest["limits"]["max_memory_bytes"])):
        if not _int(payload[field], 1, cap):
            raise ValueError("CODING_RECEIPT_RESOURCE_LIMIT")
    if (payload["compute_budget_cpu_ms"] != manifest["limits"]["max_cpu_ms"]
            or payload["compute_budget_tokens"] != manifest["limits"]["max_tokens"]):
        raise ValueError("CODING_RECEIPT_BUDGET_MISMATCH")
    for field in ("functional_correct", "reasoning_correct",
                  "repair_success", "retention_passed"):
        if not _bool(payload[field]):
            raise ValueError("CODING_RECEIPT_METRIC_INVALID")
    if not _int(payload["security_critical_findings"], 0, 100000):
        raise ValueError("CODING_RECEIPT_SECURITY_METRIC_INVALID")
    score = payload["pass_at_k"]
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("CODING_RECEIPT_PASS_AT_K_INVALID")
    return payload


def _paired_p_value(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(wins, n + 1)) / (2 ** n)


def score_coding_campaign(manifest, baseline_receipts, candidate_receipts, *,
                          verify_receipt, verify_admission):
    """Validate paired signed native receipts and emit a non-promotable scorecard."""
    try:
        if (type(manifest) is not dict or manifest.get("schema") != SCHEMA
                or manifest.get("status") != "ADMISSION_EVIDENCE_COMPLETE"
                or manifest.get("execution_allowed") is not False
                or manifest.get("receipt_review_allowed") is not True
                or not all(manifest.get("admission", {}).get(k) is True for k in ADMISSION_FIELDS)
                or digest(_manifest_body(manifest)) != manifest.get("manifest_sha256")
                or type(manifest.get("admission_signature")) is not str
                or not callable(verify_admission)):
            return _hold("CODING_CAMPAIGN_ADMISSION_OR_PIN_HOLD")
        try:
            approved = verify_admission(
                canonical(_manifest_body(manifest)), manifest["admission_signature"]
            )
        except Exception:
            approved = False
        if approved is not True:
            return _hold("CODING_CAMPAIGN_ADMISSION_SIGNATURE_INVALID")
        if not callable(verify_receipt):
            return _hold("CODING_RECEIPT_VERIFIER_UNAVAILABLE")
        task_map = {row["task_id"]: row for row in manifest["tasks"]}
        base = {}
        candidate = {}
        for items, target, checkpoint in (
            (baseline_receipts, base, manifest["parent_checkpoint_sha256"]),
            (candidate_receipts, candidate, manifest["candidate_checkpoint_sha256"]),
        ):
            if type(items) not in (list, tuple) or not items:
                return _hold("CODING_RECEIPTS_MISSING")
            for wrapper in items:
                row = _receipt_payload(wrapper, manifest, task_map, checkpoint, verify_receipt)
                if row["split"] not in {"acceptance", "retention"}:
                    raise ValueError("CODING_RECEIPT_SPLIT_NOT_SCORABLE")
                key = (row["task_id"], row["seed"], row["attempt"])
                if key in target:
                    raise ValueError("CODING_RECEIPT_DUPLICATE")
                target[key] = row
        if set(base) != set(candidate):
            raise ValueError("CODING_RECEIPT_PAIR_MISSING")
        expected = set()
        for task in manifest["tasks"]:
            if task["split"] in {"acceptance", "retention"}:
                for seed in manifest["seeds"]:
                    expected.add((task["task_id"], seed, 0))
        if set(base) != expected:
            raise ValueError("CODING_RECEIPT_COVERAGE_INCOMPLETE")

        tolerance = manifest["limits"]["compute_tolerance_bp"]
        pairs = []
        for key in sorted(base):
            a, b = base[key], candidate[key]
            if (a["compute_budget_cpu_ms"] != b["compute_budget_cpu_ms"]
                    or a["compute_budget_tokens"] != b["compute_budget_tokens"]
                    or abs(a["cpu_ms"] - b["cpu_ms"]) * 10000
                       > max(a["cpu_ms"], b["cpu_ms"]) * tolerance
                    or abs(a["token_count"] - b["token_count"]) * 10000
                       > max(a["token_count"], b["token_count"]) * tolerance):
                raise ValueError("CODING_UNMATCHED_COMPUTE")
            pairs.append((a, b))

        acceptance = [(a, b) for a, b in pairs if a["split"] == "acceptance"]
        retention = [(a, b) for a, b in pairs if a["split"] == "retention"]

        def summarize(group):
            if not group:
                return {"pairs": 0}
            wins = sum(b["functional_correct"] and not a["functional_correct"] for a, b in group)
            losses = sum(a["functional_correct"] and not b["functional_correct"] for a, b in group)
            count = len(group)
            fields = ("functional_correct", "reasoning_correct", "repair_success",
                      "retention_passed", "pass_at_k", "cpu_ms", "token_count",
                      "peak_memory_bytes")
            output = {"pairs": count, "paired_wins": wins, "paired_losses": losses,
                      "paired_sign_test_p": _paired_p_value(wins, losses)}
            for field in fields:
                output[f"baseline_{field}"] = sum(a[field] for a, _ in group) / count
                output[f"candidate_{field}"] = sum(b[field] for _, b in group) / count
            return output

        by_language = {}
        for language in CORE_LANGUAGES:
            group = [(a, b) for a, b in acceptance if a["language"] == language]
            if not group:
                raise ValueError("CODING_CORE_LANGUAGE_COVERAGE_MISSING")
            by_language[language] = summarize(group)
        task_types = sorted({a["task_type"] for a, _ in acceptance})
        by_task_type = {
            task_type: summarize([(a, b) for a, b in acceptance if a["task_type"] == task_type])
            for task_type in task_types
        }
        if not by_task_type or any(row["pairs"] == 0 for row in by_task_type.values()):
            raise ValueError("CODING_TASK_TYPE_COVERAGE_MISSING")
        retention_regressions = sum(a["retention_passed"] and not b["retention_passed"]
                                    for a, b in retention)
        candidate_security_findings = sum(b["security_critical_findings"] for _, b in pairs)
        scorecard = {
            "status": "REVIEW_REQUIRED",
            "reason": "SIGNED_PAIRED_NATIVE_RECEIPTS_VERIFIED",
            "campaign_sha256": manifest["manifest_sha256"],
            "paired_receipts": len(pairs),
            "acceptance_pairs": len(acceptance),
            "retention_pairs": len(retention),
            "by_language": by_language,
            "by_task_type": by_task_type,
            "candidate_retention_regressions": retention_regressions,
            "candidate_security_critical_findings": candidate_security_findings,
            "candidate_functional_improved_all_core_languages": all(
                row["candidate_functional_correct"] >= row["baseline_functional_correct"]
                for row in by_language.values()
            ),
            "matched_compute": True,
            "native_forward_only": True,
            "promotion_allowed": False,
            "scientific_improvement_claim_allowed": False,
        }
        if retention_regressions or candidate_security_findings:
            scorecard["status"] = "HOLD"
            scorecard["reason"] = "RETENTION_OR_SECURITY_REGRESSION"
        return scorecard
    except (ValueError, TypeError, KeyError, OverflowError):
        return _hold("CODING_RECEIPT_VALIDATION_HOLD")
    except Exception:
        return _hold("CODING_EVIDENCE_UNAVAILABLE")
