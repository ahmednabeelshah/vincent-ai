"""Vincent's consolidated research supervisor (staged, public-safe).

Reuses the existing milestone scanner and protected numerical feedback route.
No provider job submission, secret creation, credential escalation or checkpoint
mutation belongs in this public process. The private broker remains the sole
authorized executor. A health receipt is not proof of private connectivity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener

from scripts import vincent_controller as C
from scripts import vincent_native_feedback as F
from scripts import vincent_campaign as V3
from scripts import vincent_model_coder as V4

BRANCH = "research/native-learning-control-20261221"
LANE_C = {
    "id": "native-bank-contribution-v1", "track": "Unified", "kind": "composition",
    "source_sha": "5a6245f24d7f2ad79a941910e922d23463098660",
    "notebook": "notebooks/research/cpu_native_bank_contribution_v1.py",
    "notebook_sha256": "cac7b36afa0028f6fdb3898b25a0e84afd7920e94add473f8d6989af9004c276",
    "review_run": 50990513534, "contract_run": 50990513491,
    "contract_workflow": ".github/workflows/vincent-learning-control-contracts.yml",
    "predecessor_run": 353650053456587,
}
D_RECEIPT = "docs/research_intelligence/receipts/adaptive-weight-v2-independent-terminal-20261222.json"
D_COMMIT = "da2d421f4b33a6d458e80fb894f3c63e1ee4090b"
D_SOURCE = "46c474fa2e2b45824dafb8319a588001cc25863a"
D_SCHEMA = "docs/research_intelligence/ADAPTIVE_QUAL_REPORT_SCHEMA_V2.json"
D_RUN = 554421616622376
BUSY = {"ALREADY_CLAIMED", "SUBMISSION_UNCERTAIN", "SUBMITTED", "RUNNING_OR_UNKNOWN"}
AUTH = {"AUTH_REQUIRED", "PERMISSION_OR_RATE_LIMIT", "MISSING_CREDENTIAL"}
MAX_FEEDBACK_AGE_MS = 15 * 60 * 1000


class ReadHold(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(status)


def failure_kind(exc):
    # Return an allowlisted code, never raw provider text or tokens.
    status = getattr(exc, "code", None)
    if type(status) is not int and isinstance(exc, C.GateError):
        msg = str(exc)
        if msg.startswith("GitHub HTTP "):
            try:
                status = int(msg.rsplit(" ", 1)[-1])
            except ValueError:
                pass
        elif msg == "GitHub request unavailable":
            return "TRANSIENT"
        elif msg == "missing public GitHub read token":
            return "MISSING_CREDENTIAL"
    if status == 401:
        return "AUTH_REQUIRED"
    if status == 403:
        return "PERMISSION_OR_RATE_LIMIT"
    if status == 429:
        return "RATE_LIMIT"
    if status in (408, 425, 500, 502, 503, 504):
        return "TRANSIENT"
    if isinstance(exc, C.Missing) or status == 404:
        return "NOT_FOUND"
    if isinstance(exc, (URLError, TimeoutError, ConnectionError)):
        return "TRANSIENT"
    return "INVALID_OR_UNAVAILABLE"


def recovered_read(read, *, refresh=None, sleep=time.sleep):
    """Retry reads only, bounded to three attempts. An existing authorized
    refresh callback may renew an expired credential once; never escalate or
    generate a new grant. No write/submission may be passed to this function.
    The public Actions adapter deliberately has no refresh callback.
    """
    refreshed = False
    for attempt in range(3):
        try:
            return read(), {"state": "HEALTHY" if attempt == 0 else "RECOVERED", "attempts": attempt + 1}
        except Exception as exc:
            kind = failure_kind(exc)
            if kind == "AUTH_REQUIRED" and refresh is not None and not refreshed and attempt < 2:
                refreshed = True
                try:
                    refresh()
                except Exception:
                    raise ReadHold("AUTH_REQUIRED") from None
            elif kind == "TRANSIENT" and attempt < 2:
                sleep(.25 * (2 ** attempt))
            else:
                raise ReadHold(kind) from None
    raise ReadHold("TRANSIENT")


class RetryingGitHub(C.GitHub):
    """Reuses the existing GitHub transport; PATCH remains single-shot."""
    def __init__(self, token):
        super().__init__(token)
        self.recoveries = 0

    def get(self, path):
        try:
            value, health = recovered_read(lambda: self.call(path))
        except ReadHold as e:
            if e.status == "NOT_FOUND":
                raise C.Missing() from None
            raise C.GateError(e.status) from None
        self.recoveries += int(health["state"] == "RECOVERED")
        return value


def parse_proxy(issue):
    body = issue.get("body", "")
    if issue.get("title") != "Vincent public neural evolution — cumulative research evidence" or not isinstance(body, str) or not body.startswith("<!-- vincent-evolution:v3 -->"):
        raise ValueError("proxy issue ownership")
    if issue.get("state") != "open":
        return {"state": "OWNER_PAUSED", "allow_legacy_cycle": False}
    if len(body) > 60000 or body.count("```json\n") != 1:
        raise ValueError("invalid proxy receipt")
    raw = body.split("```json\n", 1)[1].split("\n```", 1)[0]
    x = json.loads(raw)
    if x.get("scope") != "PUBLIC_SYNTHETIC_ONLY" or type(x.get("total")) is not int or x["total"] < 0:
        raise ValueError("proxy receipt scope")
    route, batch = x.get("route"), x.get("last_batch")
    if not isinstance(route, dict) or route.get("private_submitted") is not False:
        raise ValueError("proxy route invalid")
    if type(x.get("accepted")) is not int or not 0 <= x["accepted"] <= x["total"]:
        raise ValueError("proxy accepted count")
    # campaign_finished only says the last runner process ended cleanly (the runner sets it False at start and True at exit), so it is not a gate.
    # Exhaustion is decided by the evidence below.
    # Stop blind repeats once a completed 50-trial archive yielded no accepted
    # change and no eligible native translation. This is evidence-based futility
    # for the legacy endless campaign, not a global experiment budget.
    if isinstance(batch, dict):
        first, end, accepted = (batch.get(k) for k in ("first", "end", "accepted"))
        if not all(type(v) is int for v in (first, end, accepted)) or not 1 <= first <= end <= x["total"] or not 0 <= accepted <= end-first+1:
            raise ValueError("invalid proxy archive")
        stalled = end-first+1 >= 50 and accepted == 0 and route.get("state") == "PUBLIC_RESEARCH" and route.get("hypothesis") is None
        if stalled:
            return {"state": "STAGNANT", "allow_legacy_cycle": False, "trials": x["total"], "accepted": x["accepted"], "last_batch_accepted": 0}
    if route.get("state") != "PUBLIC_RESEARCH" or route.get("hypothesis") is not None:
        return {"state": "REVIEW_TRANSLATION", "allow_legacy_cycle": False, "trials": x["total"], "accepted": x["accepted"]}
    return {"state": "LEGACY_CONTINUATION", "allow_legacy_cycle": True, "trials": x["total"], "accepted": x["accepted"]}


def proxy_state(api):
    try:
        return parse_proxy(api.get("/issues/17"))
    except (C.Missing, C.GateError, ValueError, TypeError, KeyError):
        return {"state": "EVIDENCE_HOLD", "allow_legacy_cycle": False}


def feedback_read():
    # Existing fixed public numerical endpoint only; no Authorization header.
    req = Request(F.URL, headers={"Accept":"application/json", "User-Agent":"Vincent-Autonomy/2"})
    with build_opener(C.NoRedirect()).open(req, timeout=5) as response:
        raw = response.read(16385)
    if len(raw) > 16384:
        raise ValueError("oversize")
    return json.loads(raw)


def broker_state(read=feedback_read, now_ms=None):
    now = int(time.time()*1000) if now_ms is None else now_ms
    try:
        x, health = recovered_read(read)
        F.validate(x, now=now)
        ts = x["observed_at_ms"]
        if ts is None or now-ts > MAX_FEEDBACK_AGE_MS:
            return {"health": "STALE", "state": "UNKNOWN", "private_connection_verified": False}
        return {"health": health["state"], "state": x["state"], "private_connection_verified": False}
    except (ReadHold, ValueError, TypeError, KeyError) as e:
        return {"health": e.status if isinstance(e, ReadHold) else "INVALID_RECEIPT",
                "state": "UNKNOWN", "private_connection_verified": False}


def resolve_review(api, candidate, branch):
    """Recover the correct exact-owner review receipt, never run CI or push source."""
    c = dict(candidate)
    try:
        C.ci_check(api, c["review_run"], c["source_sha"], branch, C.REVIEW)
        return c, False
    except (C.GateError, C.Missing):
        pass
    query = urlencode({"branch": branch, "head_sha": c["source_sha"], "event": "push", "per_page": 100})
    runs = api.get("/actions/runs?" + query).get("workflow_runs", [])
    if not isinstance(runs, list):
        raise C.GateError("invalid CI list")
    valid = set()
    for r in runs[:100]:
        if not isinstance(r, dict):
            continue
        rid = r.get("id")
        if not C.valid_id(rid) or rid == c["contract_run"]:
            continue
        if r.get("head_sha") != c["source_sha"] or r.get("head_branch") != branch or str(r.get("path", "")).split("@", 1)[0] != C.REVIEW:
            continue
        try:
            C.ci_check(api, rid, c["source_sha"], branch, C.REVIEW)
            valid.add(rid)
        except (C.GateError, C.Missing):
            continue
    if not valid:
        raise C.GateError("exact owner review unavailable")
    c["review_run"] = max(valid)
    return c, True


def declared_candidate(api, candidate, branch):
    try:
        c = C.declaration(candidate, "Unified")
        head = api.get("/branches/" + quote(branch, safe=""))["commit"]["sha"]
        C.require(C.match(C.HEX40, head), "invalid head")
        c, repaired = resolve_review(api, c, branch)
        C.verify(api, c, branch, head)
        return {"id": c["id"], "state": "PUBLIC_EVIDENCE_PASSED",
                "review_run": c["review_run"], "review_recovered": repaired,
                "source_sha": c["source_sha"], "notebook_sha256": c["notebook_sha256"]}
    except (C.GateError, C.Missing, KeyError, TypeError, ValueError):
        return {"id": candidate["id"], "state": "SOURCE_EVIDENCE_HOLD"}


def lane_d_evidence(api):
    """Pin the independently recovered numerical terminal receipt; recalculate
    completeness and outcome rather than trusting a claimed quality verdict."""
    try:
        r = json.loads(api.file(D_RECEIPT, D_COMMIT, 64000))
        schema = json.loads(api.file(D_SCHEMA, D_SOURCE, 64000))
        run = r["run"]
        m = run["reports"][0]["report"]["quality_gate"]["metrics"]
        if run["run_id"] != D_RUN or run["state"] != {"life_cycle_state":"TERMINATED", "result_state":"SUCCESS"} or run["settings"]["commit"] != D_SOURCE:
            raise ValueError("run identity")
        required = schema["required_paths"]
        if len(required) != 399 or len(set(required)) != 399:
            raise ValueError("schema count")
        for path in required:
            val = m
            for part in path.split("."):
                val = val[part]
            if type(val) not in (int, float, bool) or not math.isfinite(val):
                raise ValueError("missing numeric metric")
        if (m["actual_model"] is not True or m["parent_unchanged"] is not True
            or m["checkpoint_writes"] != 0 or m["remote_bytes_written"] != 0
            or m["semantic_coefficients"] != 617426443 or m["full_parameters"] != 73586059
            or m["optimizer_steps"] != 300):
            raise ValueError("native evidence boundary")
        test = [m["test_" + arm] for arm in ("step0","wc_orig","wc_unbounded","native_matched")]
        no_exact = all(v["exact"] == 0 for v in test)
        inferior = test[2]["loss"] > test[3]["loss"] and test[2]["acc"] <= test[3]["acc"]
        return {"state": "REJECT_SCALE" if no_exact and inferior else "REVIEW_REQUIRED",
                "run": D_RUN, "scored_paths": 399, "actual_model": True,
                "unbounded_exact": test[2]["exact"], "matched_exact": test[3]["exact"],
                "unbounded_accuracy": test[2]["acc"], "matched_accuracy": test[3]["acc"],
                "approval": False}
    except (C.GateError, C.Missing, ValueError, TypeError, KeyError, IndexError):
        return {"state": "EVIDENCE_HOLD", "approval": False}


def plan(proxy, broker, native, public, lane):
    """Deterministic, explainable decision. It cannot authorize itself."""
    if broker["health"] in AUTH:
        action = "OWNER_REAUTHORIZE_EXISTING_CONNECTION"
    elif broker["health"] not in ("HEALTHY", "RECOVERED"):
        action = "RECOVER_READS_AND_WAIT_FOR_FRESH_FEEDBACK"
    elif broker["state"] in BUSY:
        action = "RECONCILE_EXISTING_PRIVATE_RUN"
    elif broker["state"] == "QUOTA_HOLD":
        action = "WAIT_FOR_FREE_PROVIDER_CAPACITY"
    elif broker["state"] in ("AUTONOMOUS_POLICY_HOLD", "PROVIDER_ADMISSION_HOLD"):
        action = "RESOLVE_PRIVATE_ADMISSION_WITH_EXISTING_AUTHORITY"
    elif broker["state"] in ("SCHEDULER_ERROR", "AWAITING_FIRST_TICK"):
        action = "RECONCILE_PROTECTED_SCHEDULER"
    elif native["state"] == "REJECT_SCALE":
        action = "PREPARE_NEW_MATCHED_A10G_NATIVE_CAMPAIGN"
    elif any(c.get("status") == "PUBLIC_EVIDENCE_PASSED" for c in public.get("milestones", [])):
        action = "PRIVATE_REVIEW_AND_PREPARE_EXISTING_MILESTONE"
    elif lane["state"] == "PUBLIC_EVIDENCE_PASSED":
        action = "PRIVATE_REVIEW_EXISTING_BANK_DIAGNOSTIC"
    elif proxy["state"] == "STAGNANT":
        action = "DESIGN_NEW_HYPOTHESIS_FROM_PRIOR_EVIDENCE"
    else:
        action = "RECOVER_MISSING_RESEARCH_EVIDENCE"
    return {"next_action": action, "legacy_proxy_cycle": proxy["allow_legacy_cycle"],
            "native_submission_authorized": False, "promotion_authorized": False,
            "paid_compute": False, "requires_independent_actual_model_evaluation": True,
            "owner_intervention": broker["health"] in AUTH}


def repair_scan_reviews(api, public):
    """Recover only held exact-source reviews from the existing manifest."""
    branches = {b["track"]: b for b in public["branches"] if b.get("status") == "SCANNED"}
    for row in public["milestones"]:
        if row.get("status") != "HOLD" or row.get("reason") == "duplicate notebook content":
            continue
        try:
            b = branches[row["track"]]
            candidate = C.declaration({k: row[k] for k in C.FIELDS}, row["track"])
            candidate, repaired = resolve_review(api, candidate, b["branch"])
            C.verify(api, candidate, b["branch"], b["head"])
            row.update(candidate, status="PUBLIC_EVIDENCE_PASSED", review_recovered=repaired)
            row.pop("reason", None)
        except (C.GateError, C.Missing, KeyError, TypeError, ValueError):
            continue


def snapshot(api, cfg, *, feedback=feedback_read, now_ms=None):
    now = int(time.time()*1000) if now_ms is None else now_ms
    public = C.scan(api, cfg)
    repair_scan_reviews(api, public)
    proxy = proxy_state(api)
    broker = broker_state(feedback, now)
    native = lane_d_evidence(api)
    lane = declared_candidate(api, LANE_C, BRANCH)
    decision = plan(proxy, broker, native, public, lane)
    public["autonomy"] = {
        "schema": 2, "report_date_ist": datetime.fromtimestamp(now/1000, timezone(timedelta(hours=5, minutes=30))).date().isoformat(),
        "proxy": proxy, "protected_feedback": broker, "native_evidence": native,
        "lane_c_review": lane, "decision": decision,
        "private_connection_health": "NOT_ATTESTED_BY_PUBLIC_RUNNER",
    }
    public["campaign_supervisor"] = V3.snapshot(public["autonomy"])
    return public


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--publish", action="store_true")
    p.add_argument("--legacy-proxy-gate", action="store_true")
    p.add_argument("--model-proposal", default="/tmp/vincent-model-proposal.json")
    args = p.parse_args()
    if os.environ.get("GITHUB_REPOSITORY") != C.REPO:
        raise SystemExit("unexpected repository")
    if args.publish and (os.environ.get("GITHUB_REF") != "refs/heads/main" or os.environ.get("GITHUB_EVENT_NAME") not in ("schedule", "workflow_dispatch", "push")):
        raise SystemExit("publication restricted to existing scheduler")
    api = RetryingGitHub(os.environ.get("GITHUB_TOKEN"))
    if args.legacy_proxy_gate:
        result = proxy_state(api)
        print(json.dumps(result, sort_keys=True))
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
                f.write("allowed=" + str(result["allow_legacy_cycle"]).lower() + "\n")
                f.write("state=" + str(result.get("state", "EVIDENCE_HOLD")) + "\n")
        return
    cfg = json.loads(Path(".github/vincent-research-queue.json").read_text())
    result = snapshot(api, cfg)
    if args.publish:
        prior = V4.prior_receipt(api)
        if prior is None:
            try:
                candidate = json.loads(Path(args.model_proposal).read_text())
                if V4.validate_receipt(candidate):
                    prior = candidate
            except (OSError, ValueError, TypeError):
                pass
        if prior is not None:
            result["model_coding"] = prior
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.publish:
        # Existing owned issue and idempotent single-write publisher, no new cron.
        print("queue publication:", C.publish(api, cfg["queue_issue"], result))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(C.issue_body(result))


if __name__ == "__main__":
    main()
