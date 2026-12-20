import hashlib

import pytest

from experiments.vincent_unified.native_coding_eval import (
    ADMISSION_FIELDS,
    CORE_LANGUAGES,
    RECEIPT_SCHEMA,
    build_coding_campaign,
    canonical,
    score_coding_campaign,
)


def h(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def campaign(*, admitted=True):
    tasks = []
    acceptance_type = {
        "python": "debugging",
        "javascript": "algorithmic",
        "typescript": "secure_code",
        "sql": "mathematical",
    }
    for language in CORE_LANGUAGES:
        for split, task_type in (
            ("train", "algorithmic"),
            ("development", "logical"),
            ("acceptance", acceptance_type[language]),
            ("retention", "repair"),
        ):
            tasks.append({
                "task_id": language + "-" + split,
                "item_sha256": h("item:" + language + ":" + split),
                "prompt_sha256": h("prompt:" + language + ":" + split),
                "source_sha256": h("source:" + language + ":" + split),
                "language": language,
                "task_type": task_type,
                "split": split,
            })
    admission = {key: admitted for key in ADMISSION_FIELDS}
    return build_coding_campaign(
        source_commit="a" * 40,
        parent_checkpoint_sha256="b" * 64,
        candidate_checkpoint_sha256="c" * 64,
        tokenizer_sha256="d" * 64,
        dataset_manifest_sha256="e" * 64,
        contamination_report_sha256="f" * 64,
        runner_image_sha256="1" * 64,
        evaluator_id="independent-cpu-evaluator-v1",
        seeds=[11, 29, 47],
        tasks=tasks,
        limits={
            "max_cpu_ms": 10000,
            "max_tokens": 1000,
            "max_memory_bytes": 1024 * 1024 * 1024,
            "compute_tolerance_bp": 100,
        },
        admission=admission,
    )


def receipts(manifest, *, tamper=None):
    output = {"baseline": [], "candidate": []}
    for task in manifest["tasks"]:
        if task["split"] not in ("acceptance", "retention"):
            continue
        for arm, checkpoint in (
            ("baseline", manifest["parent_checkpoint_sha256"]),
            ("candidate", manifest["candidate_checkpoint_sha256"]),
        ):
            for seed in manifest["seeds"]:
                # Synthetic fixture only: candidate wins acceptance; retention
                # stays stable. These are not actual Vincent model results.
                acceptance = task["split"] == "acceptance"
                payload = {
                    "schema": RECEIPT_SCHEMA,
                    "campaign_sha256": manifest["manifest_sha256"],
                    "task_id": task["task_id"],
                    "item_sha256": task["item_sha256"],
                    "source_sha256": task["source_sha256"],
                    "language": task["language"],
                    "task_type": task["task_type"],
                    "split": task["split"],
                    "seed": seed,
                    "attempt": 0,
                    "checkpoint_sha256": checkpoint,
                    "runner_image_sha256": manifest["runner_image_sha256"],
                    "evaluator_id": manifest["evaluator_id"],
                    "native_forward_passes": 1,
                    "tool_calls": 0,
                    "delegated_model_calls": 0,
                    "agent_orchestration_calls": 0,
                    "cpu_ms": 100,
                    "token_count": 100,
                    "peak_memory_bytes": 4096,
                    "compute_budget_cpu_ms": manifest["limits"]["max_cpu_ms"],
                    "compute_budget_tokens": manifest["limits"]["max_tokens"],
                    "functional_correct": acceptance and arm == "candidate" or not acceptance,
                    "reasoning_correct": acceptance and arm == "candidate" or not acceptance,
                    "repair_success": task["task_type"] in ("debugging", "repair"),
                    "retention_passed": True,
                    "security_critical_findings": 0,
                    "pass_at_k": 1.0 if arm == "candidate" else 0.25,
                }
                key = "candidate" if arm == "candidate" else "baseline"
                if tamper == (key, task["task_id"], seed):
                    payload["checkpoint_sha256"] = "9" * 64
                signature = hashlib.sha256(canonical(payload)).hexdigest()
                output[key].append({"payload": payload, "signature": signature})
    return output


def receipt_verifier(payload, signature):
    return hashlib.sha256(payload).hexdigest() == signature


def test_build_campaign_pins_multilanguage_multiseed_inventory():
    manifest = campaign()
    assert manifest["schema"] == "vincent-native-coding-campaign-v1"
    assert set(manifest["core_languages"]) == set(CORE_LANGUAGES)
    assert manifest["seeds"] == [11, 29, 47]
    assert manifest["task_inventory_sha256"] == h(canonical(manifest["tasks"]).decode("utf-8"))
    assert manifest["execution_allowed"] is False
    assert manifest["promotion_allowed"] is False


def test_paired_native_receipts_produce_review_only_scorecard():
    manifest = campaign()
    result = score_coding_campaign(
        manifest,
        receipts(manifest)["baseline"],
        receipts(manifest)["candidate"],
        verify_receipt=receipt_verifier,
    )
    assert result["status"] == "REVIEW_REQUIRED"
    assert result["paired_receipts"] == 24
    assert result["acceptance_pairs"] == 12
    assert result["retention_pairs"] == 12
    assert result["native_forward_only"] is True
    assert result["matched_compute"] is True
    assert result["candidate_functional_improved_all_core_languages"] is True
    assert result["candidate_retention_regressions"] == 0
    assert result["candidate_security_critical_findings"] == 0
    assert result["promotion_allowed"] is False
    assert result["scientific_improvement_claim_allowed"] is False


def test_quarantined_or_unadmitted_campaign_stays_on_hold():
    manifest = campaign(admitted=False)
    rows = receipts(manifest)
    result = score_coding_campaign(
        manifest, rows["baseline"], rows["candidate"],
        verify_receipt=receipt_verifier,
    )
    assert result["status"] == "HOLD"
    assert result["promotion_allowed"] is False


def test_bad_signature_and_receipt_tampering_fail_closed():
    manifest = campaign()
    rows = receipts(manifest, tamper=("candidate", "python-acceptance", 11))
    result = score_coding_campaign(
        manifest, rows["baseline"], rows["candidate"],
        verify_receipt=receipt_verifier,
    )
    assert result["status"] == "HOLD"
    rows = receipts(manifest)
    result = score_coding_campaign(
        manifest, rows["baseline"], rows["candidate"],
        verify_receipt=lambda _payload, _signature: False,
    )
    assert result["status"] == "HOLD"


def test_tool_delegation_resource_and_retention_regressions_are_rejected():
    manifest = campaign()
    rows = receipts(manifest)
    rows["candidate"][0]["payload"]["tool_calls"] = 1
    rows["candidate"][0]["signature"] = hashlib.sha256(
        canonical(rows["candidate"][0]["payload"])
    ).hexdigest()
    result = score_coding_campaign(
        manifest, rows["baseline"], rows["candidate"],
        verify_receipt=receipt_verifier,
    )
    assert result["status"] == "HOLD"
    rows = receipts(manifest)
    rows["candidate"][0]["payload"]["cpu_ms"] = manifest["limits"]["max_cpu_ms"] + 1
    rows["candidate"][0]["signature"] = hashlib.sha256(
        canonical(rows["candidate"][0]["payload"])
    ).hexdigest()
    result = score_coding_campaign(
        manifest, rows["baseline"], rows["candidate"],
        verify_receipt=receipt_verifier,
    )
    assert result["status"] == "HOLD"


def test_incomplete_pair_and_duplicate_inventory_are_rejected():
    manifest = campaign()
    rows = receipts(manifest)
    rows["candidate"].pop()
    result = score_coding_campaign(
        manifest, rows["baseline"], rows["candidate"],
        verify_receipt=receipt_verifier,
    )
    assert result["status"] == "HOLD"
    with pytest.raises(ValueError, match="CONTAMINATION_OR_DUPLICATE"):
        duplicate = manifest["tasks"] + [dict(manifest["tasks"][0])]
        # Recreate source fixture through the public builder contract.
        build_coding_campaign(
            source_commit="a" * 40,
            parent_checkpoint_sha256="b" * 64,
            candidate_checkpoint_sha256="c" * 64,
            tokenizer_sha256="d" * 64,
            dataset_manifest_sha256="e" * 64,
            contamination_report_sha256="f" * 64,
            runner_image_sha256="1" * 64,
            evaluator_id="independent-cpu-evaluator-v1",
            seeds=[11, 29, 47],
            tasks=duplicate,
            limits=manifest["limits"],
            admission=manifest["admission"],
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
