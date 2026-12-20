"""Immutable A0-A4 experiment manifests; preparation never authorizes execution.

All approvals are represented by externally verified evidence. A complete-looking
boolean checklist cannot authorize an experiment without a separate verifier.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
import uuid
from pathlib import Path

SCHEMA = "vincent-a0-a4-manifest-v2"
SHA1 = re.compile(r"[0-9a-f]{40}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")

ADMISSION_FIELDS = frozenset({
    "dataset_admitted",
    "license_verified",
    "provenance_verified",
    "privacy_security_passed",
    "dedup_passed",
    "contamination_passed",
    "protected_checkpoint_custody",
    "trust_registry_provisioned",
    "owner_authorized",
    "independent_evaluator_ready",
    "isolated_sandbox_ready",
    "free_cpu_authorized",
})
LIMIT_FIELDS = frozenset({
    "max_train_steps",
    "max_cpu_ms",
    "max_memory_bytes",
    "max_tokens",
    "max_storage_bytes",
    "compute_tolerance_bp",
})
MECHANISMS = frozenset({
    "residual_growth",
    "transformer_depth_growth",
    "internal_width_growth",
    "global_hidden_width_growth",
    "routed_expert_growth",
    "neural_fusion",
    "knowledge_transfer",
    "routing",
    "lm_head",
    "optimizer_strategy",
})

STAGE_DESIGNS = {
    "A0": {
        "name": "baseline_reproducibility",
        "paired_candidate": False,
        "single_mechanism": False,
        "retention_required": False,
        "independent_replication": False,
        "minimum_seeds": 3,
    },
    "A1": {
        "name": "single_mechanism_ablation",
        "paired_candidate": True,
        "single_mechanism": True,
        "retention_required": False,
        "independent_replication": False,
        "minimum_seeds": 3,
    },
    "A2": {
        "name": "matched_compute_comparison",
        "paired_candidate": True,
        "single_mechanism": False,
        "retention_required": False,
        "independent_replication": False,
        "minimum_seeds": 3,
    },
    "A3": {
        "name": "retention_and_regression",
        "paired_candidate": True,
        "single_mechanism": False,
        "retention_required": True,
        "independent_replication": False,
        "minimum_seeds": 3,
    },
    "A4": {
        "name": "independent_replication",
        "paired_candidate": True,
        "single_mechanism": False,
        "retention_required": True,
        "independent_replication": True,
        "minimum_seeds": 3,
    },
}


def canonical_json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _authorization_body(body):
    """Fields whose exact values must be signed by the external owner/evaluator."""
    return {
        key: body[key]
        for key in (
            "schema", "stage", "design", "mechanism", "source_commit",
            "parent_checkpoint_sha256", "candidate_checkpoint_sha256",
            "dataset_manifest_sha256", "task_inventory_sha256",
            "tokenizer_sha256", "runner_image_sha256",
            "admission_evidence_sha256", "evaluator_id",
            "baseline_evaluator_id", "seeds", "limits", "admission",
            "created_at", "expires_at",
        )
    }


def _digest(value, pattern=SHA256):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _limits(value):
    if not isinstance(value, dict) or set(value) != LIMIT_FIELDS:
        raise ValueError("A0_A4_LIMIT_FIELDS_INVALID")
    for key in LIMIT_FIELDS - {"compute_tolerance_bp"}:
        if type(value[key]) is not int or value[key] <= 0:
            raise ValueError("A0_A4_LIMIT_VALUE_INVALID")
    if (
        type(value["compute_tolerance_bp"]) is not int
        or not 0 <= value["compute_tolerance_bp"] <= 5000
    ):
        raise ValueError("A0_A4_COMPUTE_TOLERANCE_INVALID")
    return dict(value)


def build_experiment_manifest(
    *,
    stage,
    source_commit,
    parent_checkpoint_sha256,
    dataset_manifest_sha256,
    task_inventory_sha256,
    tokenizer_sha256,
    runner_image_sha256,
    admission_evidence_sha256,
    evaluator_id,
    seeds,
    limits,
    admission,
    created_at,
    expires_at,
    mechanism=None,
    candidate_checkpoint_sha256=None,
    baseline_evaluator_id=None,
    verify_admission=None,
):
    """Build a content-addressed experiment plan; no verifier means PREPARED_HOLD."""
    if stage not in STAGE_DESIGNS:
        raise ValueError("UNKNOWN_A0_A4_STAGE")
    design = STAGE_DESIGNS[stage]
    if not _digest(source_commit, SHA1):
        raise ValueError("INVALID_A0_A4_SOURCE_COMMIT")
    for value in (
        parent_checkpoint_sha256,
        dataset_manifest_sha256,
        task_inventory_sha256,
        tokenizer_sha256,
        runner_image_sha256,
        admission_evidence_sha256,
    ):
        if not _digest(value):
            raise ValueError("INVALID_A0_A4_PINNED_DIGEST")
    if design["paired_candidate"]:
        if not _digest(candidate_checkpoint_sha256):
            raise ValueError("A0_A4_CANDIDATE_CHECKPOINT_REQUIRED")
    elif candidate_checkpoint_sha256 is not None:
        raise ValueError("A0_A4_BASELINE_MUST_NOT_PIN_CANDIDATE")
    if design["single_mechanism"]:
        if mechanism not in MECHANISMS:
            raise ValueError("A1_REQUIRES_EXACTLY_ONE_SUPPORTED_MECHANISM")
    elif mechanism is not None and mechanism not in MECHANISMS:
        raise ValueError("UNKNOWN_A0_A4_MECHANISM")
    if design["independent_replication"]:
        if not isinstance(baseline_evaluator_id, str) or not baseline_evaluator_id:
            raise ValueError("A4_INDEPENDENT_EVALUATOR_REQUIRED")
        if evaluator_id == baseline_evaluator_id:
            raise ValueError("A4_EVALUATOR_MUST_BE_INDEPENDENT")
    if not isinstance(evaluator_id, str) or not evaluator_id.strip():
        raise ValueError("A0_A4_EVALUATOR_REQUIRED")
    if (
        not isinstance(seeds, (list, tuple))
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or len(seeds) < design["minimum_seeds"]
    ):
        raise ValueError("A0_A4_REQUIRES_THREE_UNIQUE_SEEDS")
    if type(created_at) is not int or type(expires_at) is not int or created_at <= 0 or expires_at <= created_at:
        raise ValueError("A0_A4_VALIDITY_INVALID")
    if not isinstance(admission, dict) or set(admission) != ADMISSION_FIELDS or any(type(v) is not bool for v in admission.values()):
        raise ValueError("A0_A4_ADMISSION_FIELDS_INVALID")
    budget = _limits(limits)
    payload = {
        "schema": SCHEMA,
        "stage": stage,
        "design": dict(design),
        "mechanism": mechanism,
        "source_commit": source_commit,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "candidate_checkpoint_sha256": candidate_checkpoint_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "task_inventory_sha256": task_inventory_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "runner_image_sha256": runner_image_sha256,
        "admission_evidence_sha256": admission_evidence_sha256,
        "evaluator_id": evaluator_id,
        "baseline_evaluator_id": baseline_evaluator_id,
        "seeds": list(seeds),
        "limits": budget,
        "admission": dict(admission),
        "created_at": created_at,
        "expires_at": expires_at,
    }
    payload["authorization_message_sha256"] = hashlib.sha256(
        canonical_json(_authorization_body(payload))
    ).hexdigest()
    try:
        externally_verified = (
            callable(verify_admission)
            and verify_admission(
                payload["authorization_message_sha256"],
                admission_evidence_sha256,
                dict(admission),
                stage,
            ) is True
        )
    except Exception:
        externally_verified = False
    ready = all(admission.values()) and externally_verified
    payload.update({
        "admission_verified": bool(ready),
        "status": "PREPARED" if ready else "PREPARED_HOLD",
        "execution_allowed": bool(ready),
        "training_allowed": bool(ready),
        "promotion_allowed": False,
        "gpu_allowed": False,
        "paid_compute_allowed": False,
        "private_dataset_content_in_manifest": False,
        "actual_checkpoint_bytes_in_manifest": False,
        "matched_compute_required": stage in ("A1", "A2", "A3", "A4"),
        "retention_assessment_required": design["retention_required"],
        "independent_replication_required": design["independent_replication"],
        "acceptance_requires_independent_receipts": True,
        "external_sandbox_required": True,
    })
    payload["manifest_sha256"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    return payload


def verify_experiment_manifest(manifest, *, verify_admission=None, now=None):
    if not isinstance(manifest, dict):
        raise ValueError("A0_A4_MANIFEST_INVALID")
    supplied = manifest.get("manifest_sha256")
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    if (
        body.get("schema") != SCHEMA
        or not _digest(supplied)
        or hashlib.sha256(canonical_json(body)).hexdigest() != supplied
    ):
        raise ValueError("A0_A4_MANIFEST_HASH_MISMATCH")
    timestamp = int(time.time()) if now is None else now
    if type(timestamp) is not int or timestamp < body.get("created_at", timestamp) or timestamp >= body.get("expires_at", timestamp):
        raise ValueError("A0_A4_MANIFEST_EXPIRED_OR_NOT_YET_VALID")
    stage = body.get("stage")
    if type(stage) is not str or stage not in STAGE_DESIGNS or body.get("design") != STAGE_DESIGNS[stage]:
        raise ValueError("A0_A4_STAGE_DESIGN_MISMATCH")
    if any(not _digest(body.get(key), SHA256) for key in (
        "parent_checkpoint_sha256", "dataset_manifest_sha256",
        "task_inventory_sha256", "tokenizer_sha256", "runner_image_sha256",
        "admission_evidence_sha256", "authorization_message_sha256",
    )) or not _digest(body.get("source_commit"), SHA1):
        raise ValueError("A0_A4_PINNED_DIGEST_INVALID")
    design = STAGE_DESIGNS[stage]
    candidate = body.get("candidate_checkpoint_sha256")
    if ((design["paired_candidate"] and not _digest(candidate))
            or (not design["paired_candidate"] and candidate is not None)):
        raise ValueError("A0_A4_CANDIDATE_CHECKPOINT_INVALID")
    mechanism = body.get("mechanism")
    if ((design["single_mechanism"] and (type(mechanism) is not str or mechanism not in MECHANISMS))
            or (not design["single_mechanism"] and mechanism is not None
                and (type(mechanism) is not str or mechanism not in MECHANISMS))):
        raise ValueError("A0_A4_MECHANISM_INVALID")
    if design["independent_replication"] and (
        type(body.get("baseline_evaluator_id")) is not str
        or not body["baseline_evaluator_id"]
        or body.get("baseline_evaluator_id") == body.get("evaluator_id")
    ):
        raise ValueError("A0_A4_INDEPENDENT_EVALUATOR_INVALID")
    if type(body.get("evaluator_id")) is not str or not body["evaluator_id"].strip():
        raise ValueError("A0_A4_EVALUATOR_INVALID")
    seeds = body.get("seeds")
    if (type(seeds) is not list or len(seeds) < design["minimum_seeds"]
            or any(type(seed) is not int or not 0 <= seed <= 2**32-1 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("A0_A4_SEEDS_INVALID")
    _limits(body.get("limits"))
    if (type(body.get("created_at")) is not int or type(body.get("expires_at")) is not int
            or body["created_at"] <= 0 or body["expires_at"] <= body["created_at"]):
        raise ValueError("A0_A4_VALIDITY_INVALID")
    if hashlib.sha256(canonical_json(_authorization_body(body))).hexdigest() != body["authorization_message_sha256"]:
        raise ValueError("A0_A4_AUTHORIZATION_MESSAGE_MISMATCH")
    if body.get("promotion_allowed") is not False or body.get("gpu_allowed") is not False or body.get("paid_compute_allowed") is not False:
        raise ValueError("A0_A4_POLICY_VIOLATION")
    admission = body.get("admission")
    if (type(admission) is not dict or set(admission) != ADMISSION_FIELDS
            or any(type(value) is not bool for value in admission.values())):
        raise ValueError("A0_A4_ADMISSION_FIELDS_INVALID")
    if (type(body.get("execution_allowed")) is not bool
            or type(body.get("training_allowed")) is not bool
            or type(body.get("admission_verified")) is not bool
            or body.get("execution_allowed") is not body.get("admission_verified")
            or body.get("training_allowed") is not body.get("execution_allowed")):
        raise ValueError("A0_A4_ADMISSION_STATE_MISMATCH")
    if body["execution_allowed"]:
        if body.get("status") != "PREPARED" or not all(body["admission"].values()):
            raise ValueError("A0_A4_ADMISSION_INCOMPLETE")
        if not callable(verify_admission):
            raise ValueError("A0_A4_ADMISSION_VERIFIER_REQUIRED")
        try:
            verified = verify_admission(
                body["authorization_message_sha256"],
                body["admission_evidence_sha256"],
                dict(body["admission"]),
                stage,
            )
        except Exception:
            verified = False
        if verified is not True:
            raise ValueError("A0_A4_ADMISSION_SIGNATURE_INVALID")
    elif body.get("status") != "PREPARED_HOLD":
        raise ValueError("A0_A4_MANIFEST_STATUS_INVALID")
    return True


def publish_immutable_manifest(directory, manifest, *, verify_admission=None):
    """Atomically publish once into an owner-only directory; differing bytes never overwrite."""
    verify_experiment_manifest(manifest, verify_admission=verify_admission)
    root = Path(directory)
    if not root.is_absolute() or root != root.resolve() or root.is_symlink():
        raise ValueError("A0_A4_MANIFEST_ROOT_INVALID")
    try:
        dfd = os.open(
            root,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW,
        )
    except OSError as exc:
        raise ValueError("A0_A4_MANIFEST_ROOT_INVALID") from exc

    temp_name = None
    try:
        root_info = os.fstat(dfd)
        if (
            not stat.S_ISDIR(root_info.st_mode)
            or root_info.st_uid != os.geteuid()
            or stat.S_IMODE(root_info.st_mode) & 0o077
        ):
            raise ValueError("A0_A4_MANIFEST_ROOT_NOT_PRIVATE")

        data = canonical_json(manifest) + b"\n"
        name = manifest["stage"] + "-" + manifest["manifest_sha256"] + ".json"

        def existing_matches():
            existing = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
            try:
                info = os.fstat(existing)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) & 0o077
                    or info.st_nlink != 1
                ):
                    raise ValueError("A0_A4_EXISTING_MANIFEST_NOT_PRIVATE")
                chunks = []
                remaining = len(data) + 1
                while remaining:
                    block = os.read(existing, min(65536, remaining))
                    if not block:
                        break
                    chunks.append(block)
                    remaining -= len(block)
                return b"".join(chunks) == data
            finally:
                os.close(existing)

        temp_name = f".{name}.{uuid.uuid4().hex}.tmp"
        fd = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=dfd,
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())

            try:
                # Hard-link publication is atomic and never replaces an existing
                # target. The temporary name is removed before returning.
                os.link(
                    temp_name,
                    name,
                    src_dir_fd=dfd,
                    dst_dir_fd=dfd,
                    follow_symlinks=False,
                )
            except FileExistsError:
                if not existing_matches():
                    raise ValueError("A0_A4_IMMUTABLE_MANIFEST_CONFLICT")
            finally:
                try:
                    os.unlink(temp_name, dir_fd=dfd)
                    temp_name = None
                except FileNotFoundError:
                    temp_name = None

            os.fsync(dfd)
            return root / name
        except Exception:
            raise
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name, dir_fd=dfd)
            except FileNotFoundError:
                pass
        os.close(dfd)


def manifest_templates():
    """Return design-only templates; null pins are explicit and not executable."""
    return {
        stage: {
            "schema": SCHEMA,
            "stage": stage,
            "purpose": design["name"],
            "design": dict(design),
            "status": "TEMPLATE_HOLD",
            "execution_allowed": False,
            "promotion_allowed": False,
            "required_real_pins": [
                "source_commit",
                "parent_checkpoint_sha256",
                "dataset_manifest_sha256",
                "task_inventory_sha256",
                "tokenizer_sha256",
                "runner_image_sha256",
                "admission_evidence_sha256",
                "authorization_message_sha256",
                "evaluator_id",
                "seeds",
                "limits",
                "external_admission_signatures",
            ],
        }
        for stage, design in STAGE_DESIGNS.items()
    }
