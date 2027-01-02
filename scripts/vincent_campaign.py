"""V3 campaign planner, bounded code generator and numerical evaluator.

Public controller only: never reads private files, calls an LLM, grants access,
executes generated source or launches provider jobs. Existing private executor
remains the authority for exact campaign admission. Generated code is reviewable
source, not an autonomous general-purpose coding model.
"""
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

PLAN_VERSION = 1
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
ACTIVE_OWNER = "Claude"
CLAUDE_BRANCH = "research/native-learning-control-20261221"
CLAUDE_PLAN = "docs/research_intelligence/A10G_NATIVE_CAMPAIGN_PLAN_20261222.md"
BUSY = {"ALREADY_CLAIMED", "SUBMISSION_UNCERTAIN", "SUBMITTED", "RUNNING_OR_UNKNOWN"}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def research_engine(autonomy):
    """Select a distinct next scientific goal from already validated evidence.
    Do not create a new training job or compete with the active GPU campaign.
    """
    native = autonomy.get("native_evidence", {})
    if native.get("state") != "REJECT_SCALE" or native.get("actual_model") is not True:
        return {"state": "WAIT_FOR_VERIFIED_NATIVE_EVIDENCE", "campaign": None}
    if (native.get("run") != 554421616622376 or native.get("scored_paths") != 399
            or native.get("matched_exact") != 0 or native.get("unbounded_exact") != 0):
        return {"state": "EVIDENCE_HOLD", "campaign": None}
    # Reuse Claude's owner-assigned campaign, not a new copy of his workload.
    spec = {
        "version": PLAN_VERSION,
        "owner": ACTIVE_OWNER,
        "source_branch": CLAUDE_BRANCH,
        "existing_plan": CLAUDE_PLAN,
        "predecessor_run": native["run"],
        "hypothesis": "Content-weighted learning with matched nulls improves complete generated answers, not merely format.",
        "rejected": ["unbounded_contextual_scaling", "choice_aux",
                     "blind_proxy_trials"],
        "stages": ["startup_cuda_parity_memory", "matched_adapter_learning",
                   "qualified_registered_parameter_learning", "independent_evaluation"],
        "hardware": ["A10G", "RTX_PRO_6000_ONLY_IF_SEPARATELY_QUALIFIED"],
        "registered_parameters": 73586059,
        "semantic_coefficients": 617426443,
        "arms": ["candidate", "matched_control", "mechanism_null"],
        "evaluation": {
            "minimum_paired_seeds": 3,
            "primary": "generated_exact",
            "minimum_gain_pp": 3,
            "max_retention_ce_increase": 0.10,
            "max_template_loss": 0.03,
            "every_seed_positive": True,
            "independent_validation_required": True,
        },
        "free_only": True, "immutable_parent": True, "cpu_serving": True,
        "standing_policy": False, "owner_campaign_approval_required": True,
        "promotion_authorized": False,
    }
    return {"state": "EXISTING_CAMPAIGN_ASSIGNED", "campaign": spec,
            "campaign_id": digest(spec)}


def coding_engine(research):
    """Generate a deterministic evaluator entrypoint only, with no model or
    arbitrary-code execution. Never modify active agent files or workflows.
    """
    if research.get("state") != "EXISTING_CAMPAIGN_ASSIGNED":
        return {"state": "WAIT_FOR_CAMPAIGN", "source": None}
    spec = research["campaign"]
    if digest(spec) != research["campaign_id"]:
        raise ValueError("campaign identity mismatch")
    # JSON encoded into a Python string literal; never interpolate executable text.
    encoded = repr(json.dumps(spec, sort_keys=True, allow_nan=False))
    source = (
        '# Generated V3 evaluator; public numeric evidence only.\n'
        'import json, sys\n'
        'from scripts.vincent_campaign import evaluate_campaign\n'
        'SPEC = json.loads(' + encoded + ')\n'
        'if __name__ == "__main__":\n'
        '    print(json.dumps(evaluate_campaign(SPEC, json.load(sys.stdin)), sort_keys=True))\n'
    )
    return {"state": "REVIEWABLE_EVALUATOR_GENERATED",
            "kind": "deterministic_template", "source": source,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "arbitrary_coding_verified": False}


def training_engine(autonomy, research):
    """Report campaign routing only. Do not infer authorization from readiness.
    The private executor is not callable from the public runner.
    """
    broker = autonomy.get("protected_feedback", {})
    state = broker.get("state", "UNKNOWN")
    health = broker.get("health", "UNKNOWN")
    if health not in ("HEALTHY", "RECOVERED"):
        step = "RECOVER_EXISTING_CONNECTION"
    elif state in BUSY or state == "UNKNOWN":
        step = "RECONCILE_PRIVATE_RUN"
    elif state == "QUOTA_HOLD":
        step = "WAIT_FREE_CAPACITY"
    elif state in ("AUTONOMOUS_POLICY_HOLD", "PROVIDER_ADMISSION_HOLD",
                   "SCHEDULER_ERROR", "AWAITING_FIRST_TICK"):
        step = "PROTECTED_ADMISSION_REQUIRED"
    elif research.get("state") == "EXISTING_CAMPAIGN_ASSIGNED":
        step = "AWAIT_CLAUDE_EXACT_REVIEWED_CAMPAIGN"
    else:
        step = "WAIT_VERIFIED_RESEARCH"
    return {"state": step, "executor": "existing_protected_mcp",
            "owner_campaign_approval_required": True, "standing_policy": False,
            "compute_submitted": False, "private_read_verified": False,
            "paid_compute": False, "no_automatic_retry": True}


def _finite(x, low=0, high=None):
    return (type(x) in (int, float) and math.isfinite(x) and x >= low
            and (high is None or x <= high))


def evaluate_campaign(spec, report):
    """Evaluate matched numeric evidence against an immutable campaign spec.
    This does not authenticate a receipt or confer candidate promotion. A report
    can be forged: protected run identity and independent checks are separate.
    """
    hold = {"state": "EVIDENCE_HOLD", "quality_claim_allowed": False,
            "promotion_authorized": False}
    try:
        if (not isinstance(spec, dict) or spec.get("version") != PLAN_VERSION
                or not isinstance(report, dict) or report["campaign_id"] != digest(spec)
                or report["actual_model"] is not True or report["paid_compute"] is not False
                or report["parent_unchanged"] is not True
                or report["semantic_coefficients"] != spec["semantic_coefficients"]
                or report["registered_parameters"] != spec["registered_parameters"]):
            return hold
        for key, pattern in (("source_sha", HEX40), ("review_digest", HEX64),
                             ("parent_sha256", HEX64), ("split_sha256", HEX64)):
            if not isinstance(report[key], str) or not pattern.fullmatch(report[key]):
                return hold
        if type(report["run_id"]) is not int or report["run_id"] <= 0:
            return hold
        rows = report["seeds"]
        rule = spec["evaluation"]
        if not isinstance(rows, list) or not rule["minimum_paired_seeds"] <= len(rows) <= 100:
            return hold
        seen, gains, retention, template = set(), [], [], []
        for row in rows:
            seed = row["seed"]
            if type(seed) is not int or seed < 0 or seed in seen:
                return hold
            seen.add(seed)
            base, control, null = (row[k] for k in spec["arms"])
            if len({base["steps"], control["steps"], null["steps"]}) != 1:
                return hold
            if type(base["steps"]) is not int or base["steps"] <= 0:
                return hold
            for arm in (base, control, null):
                if not (_finite(arm["generated_exact"], high=1)
                        and _finite(arm["template_accuracy"], high=1)
                        and _finite(arm["retention_ce"])):
                    return hold
            gains.append(base["generated_exact"] - max(control["generated_exact"], null["generated_exact"]))
            retention.append(base["retention_ce"] - control["retention_ce"])
            template.append(control["template_accuracy"] - base["template_accuracy"])
        mean = statistics.fmean(gains)
        passed = (mean >= rule["minimum_gain_pp"]/100
                  and all(x > 0 for x in gains)
                  and max(retention) <= rule["max_retention_ce_increase"]
                  and max(template) <= rule["max_template_loss"])
        return {"state": "NUMERIC_GATES_PASSED_REVIEW_REQUIRED" if passed else "NUMERIC_GATES_FAILED",
                "paired_seeds": len(gains), "mean_gain_pp": mean*100,
                "worst_retention_ce_increase": max(retention),
                "worst_template_loss": max(template),
                "quality_claim_allowed": False, "promotion_authorized": False,
                "independent_receipt_authentication_required": True}
    except (KeyError, TypeError, ValueError, OverflowError):
        return hold


def snapshot(autonomy):
    research = research_engine(autonomy)
    coding = coding_engine(research)
    training = training_engine(autonomy, research)
    native = autonomy.get("native_evidence", {})
    # V2 already verified the 399-field pinned terminal numeric evidence.
    evaluation = {"state": "REJECT_PREVIOUS_SCALE" if native.get("state") == "REJECT_SCALE"
                  else "AWAIT_VERIFIED_EVIDENCE",
                  "previous_run": native.get("run"), "scored_paths": native.get("scored_paths"),
                  "quality_claim_allowed": False, "promotion_authorized": False}
    return {"schema": 3, "research": research, "coding": coding,
            "training": training, "evaluation": evaluation,
            "standing_policy": False, "external_api_used": False}


def write_artifacts(campaign, directory):
    """Save only generated review material in the existing public runner."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    (target / "campaign.json").write_text(json.dumps(campaign, indent=2, sort_keys=True)+"\n")
    code = campaign["coding"].get("source")
    if code:
        (target / "evaluate_campaign.py").write_text(code, encoding="utf-8")
