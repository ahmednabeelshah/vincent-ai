"""CPU-only client contract for authenticated Vincent MCP coordinators.

Transport must be the existing authenticated execute_job interface and return
its decoded response. This module never grants authority, obtains credentials,
runs compute locally, or replaces provider-side reservation/lease enforcement.
An ambiguous submit is consumed; reconcile it with the provider, never retry.
"""
import re

WORKLOAD = "research-cpu-v1"
_SHA = re.compile(r"[0-9a-f]{40}\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_PATH = re.compile(r"notebooks/research/cpu_[a-zA-Z0-9_]+\.py\Z")


class CPUAdmissionError(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise CPUAdmissionError(reason)


class NativeCPUDispatch:
    """One exact reviewed request; no caller-selectable workload or fallback."""
    def __init__(self, execute_job, *, commit, path, ci_run, digest):
        require(callable(execute_job), "TRANSPORT_REQUIRED")
        require(isinstance(commit, str) and _SHA.fullmatch(commit), "INVALID_COMMIT")
        require(isinstance(path, str) and _PATH.fullmatch(path), "CPU_NOTEBOOK_REQUIRED")
        require(type(ci_run) is int and ci_run > 0, "INVALID_CI_RUN")
        require(isinstance(digest, str) and _DIGEST.fullmatch(digest), "INVALID_REVIEW_DIGEST")
        self._transport = execute_job
        self._fields = dict(commit=commit, path=path, ci_run=ci_run, digest=digest)
        self._attempted = False
        self._ready = False

    def _call(self, action):
        return self._transport(workload_id=WORKLOAD, timeout_seconds=0,
            request_id=self._fields["digest"][:32],
            parameters=dict(self._fields, action=action))

    def _identity(self, report):
        require(isinstance(report, dict), "UNKNOWN_PROVIDER_RESPONSE")
        require(report.get("commit") == self._fields["commit"] and
                report.get("digest") == self._fields["digest"], "REVIEW_IDENTITY_MISMATCH")
        require(report.get("accelerator") == "CPU", "NON_CPU_ROUTE")
        require(report.get("paid_compute") is False, "FREE_COMPUTE_NOT_VERIFIED")
        require(type(report.get("job_timeout_seconds")) is int and
                report["job_timeout_seconds"] == 0 and
                type(report.get("task_timeout_seconds")) is int and
                report["task_timeout_seconds"] == 0, "PROVIDER_POLICY_MISMATCH")

    def prepare(self):
        require(not self._attempted, "SUBMISSION_ALREADY_ATTEMPTED_RECONCILE")
        self._ready = False
        report = self._call("prepare")
        require(isinstance(report, dict) and report.get("status") == "READY",
                "PROVIDER_NOT_READY")
        self._identity(report)
        require("existing_job_id" in report and report["existing_job_id"] is None
                and report.get("compute_submitted") is False, "EXISTING_OR_UNKNOWN_JOB")
        self._ready = True
        return dict(report)

    def submit(self, *, owner_authorized, custody_admitted):
        # These flags are caller attestations, NOT provider ACL or lease grants.
        require(owner_authorized is True and custody_admitted is True, "ADMISSION_REQUIRED")
        require(self._ready and not self._attempted, "NOT_READY_OR_ALREADY_ATTEMPTED")
        # Consume before transport: a lost reply may already have submitted a job.
        self._attempted, self._ready = True, False
        report = self._call("submit")
        self._identity(report)
        require(report.get("status") == "SUBMITTED" and
                report.get("registered") is True and report.get("settings_verified") is True
                and all(type(report.get(k)) is int and report[k] > 0
                        for k in ("job_id", "run_id", "task_run_id")),
                "UNKNOWN_SUBMISSION_RECONCILE")
        return dict(report)
