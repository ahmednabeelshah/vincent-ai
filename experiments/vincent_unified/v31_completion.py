"""V3.1 evidence tooling, deliberately incapable of launching or promoting a run.

Private inputs and individual evaluation results remain on the authorized host.
Public CI uses invented fixtures only. All returned records are unsigned until
an independently administered verifier validates the exact canonical bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

from .a0_a4_manifests import verify_experiment_manifest

HEX = re.compile(r"[0-9a-f]{64}\Z")
REV = re.compile(r"[0-9a-f]{40}\Z")
ROLES = {
    "dataset_rights": "dataset_reviewer",
    "dataset_provenance": "dataset_reviewer",
    "custody_restore": "custodian",
    "isolated_evaluation": "evaluator",
    "cpu_workspace": "workspace_admin",
    "execution_owner": "owner",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _hex(value, pattern=HEX):
    return type(value) is str and pattern.fullmatch(value) is not None


def _require(ok, code):
    if not ok:
        raise ValueError(code)


def _relative(name):
    _require(type(name) is str and name and "\\" not in name and "\x00" not in name,
             "SNAPSHOT_PATH_INVALID")
    path = PurePosixPath(name)
    _require(not path.is_absolute() and name == path.as_posix()
             and all(p not in {".", ".."} for p in name.split("/")),
             "SNAPSHOT_PATH_INVALID")
    return path.parts


def _open_beneath(root_fd, name):
    """Walk by directory descriptors; do not follow symlinks at any depth."""
    parts = _relative(name)
    fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=fd)
            os.close(fd)
            fd = child
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                       dir_fd=fd)
    finally:
        os.close(fd)


def verify_snapshot(root, *, repository, revision, split, inventory, max_bytes):
    """Hash every declared split file; never download data or grant admission.

    The pinned inventory defines the exact selected files, not the whole upstream
    repository. Additional files must not be read by subsequent row selection.
    This detects byte drift, not licensing or semantic contamination.
    """
    _require(type(repository) is str and re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository), "SNAPSHOT_REPOSITORY")
    _require(_hex(revision, REV), "SNAPSHOT_MOVING_REVISION")
    _require(type(split) is str and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", split),
             "SNAPSHOT_SPLIT")
    _require(type(inventory) is list and inventory and type(max_bytes) is int
             and max_bytes > 0, "SNAPSHOT_BUDGET")
    names = set()
    checked = []
    total = 0
    for item in inventory:
        _require(type(item) is dict and set(item) == {"path", "bytes", "sha256"},
                 "SNAPSHOT_INVENTORY")
        _relative(item["path"])
        _require(item["path"] not in names and _hex(item["sha256"])
                 and type(item["bytes"]) is int and item["bytes"] > 0,
                 "SNAPSHOT_INVENTORY")
        names.add(item["path"])
        total += item["bytes"]
        checked.append(dict(item))
    _require(total <= max_bytes, "SNAPSHOT_BUDGET")
    root = Path(root)
    _require(root.is_absolute() and root == root.resolve(), "SNAPSHOT_ROOT")
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for item in checked:
            fd = _open_beneath(root_fd, item["path"])
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1
                         and before.st_size == item["bytes"], "SNAPSHOT_FILE_TYPE_SIZE")
                h = hashlib.sha256()
                remaining = item["bytes"]
                while remaining:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    _require(bool(chunk), "SNAPSHOT_TRUNCATED")
                    remaining -= len(chunk)
                    h.update(chunk)
                _require(not stream.read(1), "SNAPSHOT_GROWTH")
                after = os.fstat(stream.fileno())
                identity = lambda s: (s.st_dev, s.st_ino, s.st_size,
                                      s.st_mtime_ns, s.st_ctime_ns)
                _require(identity(before) == identity(after)
                         and h.hexdigest() == item["sha256"], "SNAPSHOT_HASH_MISMATCH")
                second = _open_beneath(root_fd, item["path"])
                try:
                    _require(identity(after) == identity(os.fstat(second)),
                             "SNAPSHOT_REPLACED")
                finally:
                    os.close(second)
    finally:
        os.close(root_fd)
    checked.sort(key=lambda x: x["path"])
    body = {"schema": "vincent-v31-split-inventory-v1", "repository": repository,
            "revision": revision, "split": split, "inventory_sha256": digest(checked),
            "file_count": len(checked), "bytes": total}
    return {**body, "snapshot_sha256": digest(body), "admitted": False,
            "training_allowed": False, "evaluation_allowed": False}


def audit_workpack(workpack, registry):
    """Audit all registry identities; report missing evidence, never mutate it."""
    rows = registry["datasets"]
    entries = workpack["datasets"]
    ids = [row["repo"] for row in rows]
    _require(len(ids) == len(set(ids)) == len(entries)
             and set(ids) == {entry["repository"] for entry in entries},
             "WORKPACK_REGISTRY_DRIFT")
    _require(workpack["dataset_count"] == len(ids), "WORKPACK_COUNT")
    out = []
    for entry in sorted(entries, key=lambda x: x["repository"]):
        evidence = entry["admission_evidence"]
        missing = []
        for name, value in evidence.items():
            if name in {"reviewer_one", "reviewer_two", "rights_scope"}:
                missing.extend(name + "." + key for key, val in value.items()
                               if val is None or val == "")
            elif name == "claim_results":
                missing.extend("claim." + key for key, val in value.items()
                               if val != "PASS")
            elif value is None or value == "":
                missing.append(name)
        if not _hex(evidence.get("immutable_source_revision"), REV):
            missing.append("immutable_revision_not_pinned")
        for name in ("reviewer_one", "reviewer_two"):
            if not evidence[name].get("signature"):
                missing.append(name + ".verified_signature")
        if evidence["reviewer_one"].get("identity") == evidence["reviewer_two"].get("identity"):
            missing.append("distinct_reviewers")
        out.append({"repository": entry["repository"], "missing": sorted(set(missing)),
                    "status": "QUARANTINED_PENDING_EXTERNAL_VERIFICATION"})
    return {"schema": "vincent-v31-admission-audit-v1",
            "registry_sha256": digest(registry), "workpack_sha256": digest(workpack),
            "registered": len(ids), "admitted_by_audit": 0, "datasets": out}


def check_evaluation_cases(*, campaign_sha256, task_id, task_type, split,
                           checkpoint_sha256, runner_image_sha256, seed,
                           spec_sha256, spec, observations, verify_observation):
    """Independently compare exact case observations against a pinned test spec.

    Observations must come from a separately attested isolated executor; this
    function never runs candidate code. Expected values are digests of canonical
    JSON, allowing code/debugging I/O, reasoning answers and retention tests.
    The caller keeps spec and observations private for a real held-out suite.
    """
    _require(_hex(campaign_sha256) and type(task_id) is str and task_id
             and task_type in {"coding", "debugging", "reasoning", "retention"}
             and split in {"development", "acceptance", "retention"}
             and all(_hex(pin) for pin in (checkpoint_sha256, runner_image_sha256, spec_sha256))
             and type(seed) is int and 0 <= seed < 2**32,
             "EVALUATION_BINDING")
    _require((task_type == "retention") == (split == "retention"),
             "EVALUATION_SPLIT")
    _require(type(spec) is list and spec and type(observations) is list
             and len(spec) == len(observations) and callable(verify_observation),
             "EVALUATION_EVIDENCE_REQUIRED")
    expected = {}
    for case in spec:
        _require(type(case) is dict and set(case) == {"case_id", "input_sha256", "expected_sha256"}
                 and type(case["case_id"]) is str and case["case_id"]
                 and case["case_id"] not in expected and _hex(case["expected_sha256"])
                 and _hex(case["input_sha256"]),
                 "EVALUATION_SPEC")
        expected[case["case_id"]] = (case["input_sha256"], case["expected_sha256"])
    spec_pin = digest(spec)
    _require(spec_pin == spec_sha256, "EVALUATION_SPEC_PIN_MISMATCH")
    seen = set()
    successes = 0
    for wrapper in observations:
        _require(type(wrapper) is dict and set(wrapper) == {"payload", "signature"},
                 "EVALUATION_OBSERVATION")
        row = wrapper["payload"]
        _require(type(row) is dict and set(row) == {
            "campaign_sha256", "task_id", "task_type", "split", "spec_sha256", "case_id", "input_sha256",
            "checkpoint_sha256", "runner_image_sha256", "seed", "output_sha256",
            "exit_status", "network_isolated", "timed_out"},
            "EVALUATION_OBSERVATION")
        _require(row["campaign_sha256"] == campaign_sha256 and row["task_id"] == task_id
                 and row["task_type"] == task_type and row["split"] == split
                 and row["spec_sha256"] == spec_pin and row["case_id"] in expected
                 and row["input_sha256"] == expected[row["case_id"]][0]
                 and row["case_id"] not in seen and _hex(row["checkpoint_sha256"])
                 and _hex(row["runner_image_sha256"]) and type(row["seed"]) is int
                 and 0 <= row["seed"] < 2**32 and _hex(row["output_sha256"])
                 and row["network_isolated"] is True and type(row["timed_out"]) is bool
                 and type(row["exit_status"]) is int, "EVALUATION_OBSERVATION_BINDING")
        bindings = (row["checkpoint_sha256"], row["runner_image_sha256"], row["seed"])
        _require(bindings == (checkpoint_sha256, runner_image_sha256, seed),
                 "EVALUATION_MIXED_RUN")
        _require(type(wrapper["signature"]) is str and bool(wrapper["signature"])
                 and verify_observation(canonical(row), wrapper["signature"]) is True,
                 "EVALUATION_SIGNATURE")
        seen.add(row["case_id"])
        successes += int(row["exit_status"] == 0 and not row["timed_out"]
                         and row["output_sha256"] == expected[row["case_id"]][1])
    return {"schema": "vincent-v31-case-score-v1", "campaign_sha256": campaign_sha256,
            "task_id": task_id, "task_type": task_type, "split": split,
            "spec_sha256": spec_pin, "checkpoint_sha256": checkpoint_sha256,
            "runner_image_sha256": runner_image_sha256, "seed": seed,
            "cases": len(expected), "passed": successes,
            "all_passed": successes == len(expected),
            "observations_sha256": digest(observations),
            "promotion_allowed": False, "scientific_claim_allowed": False}


def restore_drill(source, destination, root_sha256):
    """Rebuild a complete CAS lineage into an empty, distinct recovery store.

    Both stores must be authorized in the calling environment. The caller must
    serialize custody and hold independent leases for real private restoration.
    This does not issue a custodian signature or modify the source.
    """
    src, dst = source.root.resolve(), destination.root.resolve()
    _require(src != dst and not src.is_relative_to(dst) and not dst.is_relative_to(src),
             "RESTORE_DESTINATION_MUST_DIFFER")
    _require(destination.usage_bytes() == 0, "RESTORE_DESTINATION_NOT_EMPTY")
    original = source.verify_checkpoint(root_sha256)
    parent = None
    transferred = 0
    for pin in original["lineage"]:
        entry = source.verify_checkpoint(pin)
        _require(entry["parent_manifest_sha256"] == parent, "RESTORE_LINEAGE")
        data = source.get(entry["checkpoint_sha256"])
        restored = destination.put_checkpoint(data, parent_manifest_sha256=parent,
                                               metadata=entry["metadata"])
        _require(restored["manifest_sha256"] == pin and
                 destination.get(entry["checkpoint_sha256"]) == data,
                 "RESTORE_READBACK")
        transferred += len(data)
        parent = pin
    final = destination.verify_checkpoint(root_sha256)
    _require(final == original == source.verify_checkpoint(root_sha256),
             "RESTORE_PARENT_DRIFT")
    return {"schema": "vincent-v31-restore-drill-v1", "root_sha256": root_sha256,
            "lineage_sha256": digest(original["lineage"]), "objects_restored": len(original["lineage"]),
            "checkpoint_bytes_read": transferred, "byte_readback_verified": True,
            "independent_custody_attested": False, "candidate_write_authorized": False}


def cpu_preflight(*, source_commit, notebook_sha256, reviewed_ci, prepare, now,
                  max_age_seconds=900):
    """Check observed exact-source free CPU evidence; it is never authorization."""
    _require(_hex(source_commit, REV) and _hex(notebook_sha256) and type(now) is int
             and type(max_age_seconds) is int and 0 < max_age_seconds <= 3600, "CPU_PREFLIGHT_INPUT")
    expected = {"source_commit": source_commit, "notebook_sha256": notebook_sha256}
    checks = {
        "exact_reviewed_ci": reviewed_ci.get("head_sha") == source_commit
            and reviewed_ci.get("conclusion") == "success"
            and type(reviewed_ci.get("run_id")) is int and reviewed_ci["run_id"] > 0,
        "exact_source_prepare": all(prepare.get(k) == v for k, v in expected.items()),
        "fresh": type(prepare.get("observed_at")) is int
            and 0 <= now - prepare["observed_at"] <= max_age_seconds,
        "free_cpu": prepare.get("workload") == "research-cpu-v1"
            and prepare.get("accelerator") == "CPU" and prepare.get("paid_compute") is False
            and prepare.get("gpu") is False,
        "ready": prepare.get("status") == "READY" and prepare.get("compute_submitted") is False
            and "existing_job_id" in prepare and prepare["existing_job_id"] is None,
        "zero_timeout_overrides": all(type(prepare.get(k)) is int and prepare[k] == 0
                                      for k in ("job_timeout", "task_timeout")),
        "no_visible_active_run": type(prepare.get("visible_active_count")) is int
            and prepare["visible_active_count"] == 0,
    }
    return {**expected, "schema": "vincent-v31-cpu-preflight-v1",
            "observed_at": now, "checks": checks, "ci_sha256": digest(reviewed_ci),
            "prepare_sha256": digest(prepare),
            "status": "SCOPED_CPU_EVIDENCE_READY" if all(checks.values()) else "HOLD",
            "workspace_attestation_verified": False, "execution_allowed": False}


def build_approval_request(manifest, *, evidence_pins, now):
    """Bind exact stage content and independently verifiable evidence pins.

    Only held manifests are accepted: this request cannot serve as a launch
    manifest, and cannot transition them to PREPARED.
    """
    verify_experiment_manifest(manifest, now=now)
    _require(manifest["status"] == "PREPARED_HOLD" and manifest["execution_allowed"] is False,
             "APPROVAL_REQUIRES_HELD_MANIFEST")
    _require(type(evidence_pins) is dict and set(evidence_pins) == set(ROLES)
             and all(_hex(v) for v in evidence_pins.values()), "APPROVAL_EVIDENCE_PINS")
    _require(len(set(evidence_pins.values())) == len(ROLES), "APPROVAL_REUSED_EVIDENCE")
    _require(digest(evidence_pins) == manifest["admission_evidence_sha256"],
             "APPROVAL_MANIFEST_EVIDENCE_MISMATCH")
    body = {"schema": "vincent-v31-approval-request-v1",
            "stage": manifest["stage"], "manifest_sha256": manifest["manifest_sha256"],
            "authorization_message_sha256": manifest["authorization_message_sha256"],
            "evidence_pins": dict(evidence_pins), "expires_at": manifest["expires_at"],
            "source_commit": manifest["source_commit"]}
    return {**body, "request_sha256": digest(body), "execution_allowed": False}


def audit_approvals(request, manifest, envelopes, *, verify_signature, now):
    """Check detached role-bound evidence; final submission is a separate gate.

    verify_signature(role, identity, canonical_payload, signature) must be backed
    by independently administered trust. No embedded keys or unsigned fallback.
    """
    reconstructed = build_approval_request(manifest, evidence_pins=request["evidence_pins"],
                                           now=now)
    _require(request == reconstructed, "APPROVAL_REQUEST_MISMATCH")
    _require(type(envelopes) is dict and set(envelopes) <= set(ROLES),
             "APPROVAL_ENVELOPES")
    missing = sorted(set(ROLES) - set(envelopes))
    invalid = []
    identities = set()
    for name, wrapper in sorted(envelopes.items()):
        try:
            _require(type(wrapper) is dict and set(wrapper) == {"payload", "signature"},
                     "APPROVAL_WRAPPER")
            row = wrapper["payload"]
            _require(type(row) is dict and set(row) == {"request_sha256", "kind", "role",
                "identity", "evidence_sha256", "issued_at", "expires_at", "decision"},
                "APPROVAL_PAYLOAD")
            _require(row["request_sha256"] == request["request_sha256"]
                     and row["kind"] == name and row["role"] == ROLES[name]
                     and row["evidence_sha256"] == request["evidence_pins"][name]
                     and row["decision"] == "APPROVE" and type(row["identity"]) is str
                     and row["identity"] and row["identity"] not in identities
                     and type(row["issued_at"]) is int and type(row["expires_at"]) is int
                     and 0 < row["issued_at"] <= now < row["expires_at"] <= request["expires_at"],
                     "APPROVAL_BINDING")
            _require(callable(verify_signature) and type(wrapper["signature"]) is str
                     and bool(wrapper["signature"]) and verify_signature(
                         row["role"], row["identity"], canonical(row), wrapper["signature"]) is True,
                     "APPROVAL_SIGNATURE")
            identities.add(row["identity"])
        except Exception:
            invalid.append(name)
    return {"schema": "vincent-v31-approval-audit-v1", "request_sha256": request["request_sha256"],
            "missing": missing, "invalid": invalid,
            "status": "EVIDENCE_REVIEWED_NOT_AUTHORIZED" if not missing and not invalid else "HOLD",
            "execution_allowed": False, "training_allowed": False, "promotion_allowed": False}
