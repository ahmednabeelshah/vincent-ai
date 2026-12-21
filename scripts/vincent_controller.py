"""Read-only public research scanner. Never calls a private executor."""
import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "ahmednabeelshah/vincent-ai"
MANIFEST = ".github/vincent-major-milestones.json"
MARKER = "<!-- vincent-controller-managed:v1 -->"
TITLE = "Vincent autonomous research milestone queue"
REVIEW = ".github/workflows/vincent-reviewed-research.yml"
KINDS = {"full-network-parity", "learning", "source-inventory",
         "inference-parity", "composition", "checkpoint-recovery"}
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
NOTEBOOK = re.compile(r"notebooks/research/cpu_[a-zA-Z0-9_]+\.py\Z")
WORKFLOW = re.compile(r"\.github/workflows/[a-zA-Z0-9_-]+\.ya?ml\Z")
FIELDS = {"id", "track", "kind", "source_sha", "notebook", "notebook_sha256",
          "review_run", "contract_run", "contract_workflow", "predecessor_run"}


class Missing(Exception):
    pass


class GateError(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GitHub:
    def __init__(self, token):
        if not token:
            raise GateError("missing public GitHub read token")
        self.token = token
        self.opener = build_opener(NoRedirect())

    def call(self, path, data=None):
        if not path.startswith("/") or path.startswith("//"):
            raise GateError("invalid API path")
        req = Request(
            "https://api.github.com/repos/" + REPO + path,
            data=None if data is None else json.dumps(data).encode(),
            method="GET" if data is None else "PATCH",
            headers={"Authorization": "Bearer " + self.token,
                     "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28",
                     "Content-Type": "application/json",
                     "User-Agent": "vincent-milestone-controller/1"},
        )
        try:
            with self.opener.open(req, timeout=10) as response:
                raw = response.read(4_000_001)
        except HTTPError as e:
            if e.code == 404:
                raise Missing() from None
            raise GateError("GitHub HTTP " + str(e.code)) from None
        except (URLError, TimeoutError):
            raise GateError("GitHub request unavailable") from None
        if len(raw) > 4_000_000:
            raise GateError("oversized API response")
        try:
            return json.loads(raw)
        except ValueError:
            raise GateError("invalid API response") from None

    def get(self, path):
        return self.call(path)

    def patch(self, path, data):
        return self.call(path, data)

    def file(self, path, ref, limit=512_000):
        obj = self.get("/contents/" + quote(path, safe="/") + "?" +
                       urlencode({"ref": ref}))
        if (obj.get("type") != "file" or obj.get("encoding") != "base64"
                or type(obj.get("size")) is not int or not 0 <= obj["size"] <= limit):
            raise GateError("unexpected public source file")
        try:
            raw = base64.b64decode("".join(obj["content"].split()), validate=True)
        except (ValueError, KeyError, TypeError):
            raise GateError("invalid public source encoding") from None
        if len(raw) != obj["size"]:
            raise GateError("public source size mismatch")
        return raw


def require(condition, reason):
    if not condition:
        raise GateError(reason)


def match(pattern, value):
    return isinstance(value, str) and bool(pattern.fullmatch(value))


def valid_id(value):
    return type(value) is int and 0 < value < 10**16


def declaration(c, track):
    require(isinstance(c, dict) and set(c) == FIELDS, "invalid declaration fields")
    require(c["track"] == track and match(SLUG, c["id"]), "invalid track or id")
    require(isinstance(c["kind"], str) and c["kind"] in KINDS, "invalid major milestone kind")
    require(match(HEX40, c["source_sha"]) and match(HEX64, c["notebook_sha256"]),
            "invalid immutable source identity")
    require(match(NOTEBOOK, c["notebook"]), "invalid CPU notebook path")
    require(match(WORKFLOW, c["contract_workflow"]) and c["contract_workflow"] != REVIEW,
            "invalid separate contract workflow")
    require(valid_id(c["review_run"]) and valid_id(c["contract_run"])
            and c["review_run"] != c["contract_run"], "invalid distinct CI ids")
    require(c["predecessor_run"] is None or valid_id(c["predecessor_run"]),
            "invalid predecessor run")
    return dict(c)


def ci_check(api, run_id, sha, branch, workflow):
    run = api.get("/actions/runs/" + str(run_id))
    require(run.get("id") == run_id and run.get("head_sha") == sha
            and run.get("head_branch") == branch and run.get("event") == "push",
            "CI source, branch or trigger mismatch")
    require(str(run.get("path", "")).split("@", 1)[0] == workflow,
            "CI workflow mismatch")
    require(run.get("status") == "completed" and run.get("conclusion") == "success",
            "CI not successfully completed")
    actor = (run.get("actor") or {}).get("login", "")
    require(isinstance(actor, str) and actor.lower() == REPO.split("/")[0].lower(),
            "CI actor is not repository owner")


def verify(api, c, branch, head):
    sha = c["source_sha"]
    if sha != head:
        compare = api.get("/compare/" + sha + "..." + head + "?per_page=1")
        require(compare.get("status") in ("ahead", "identical") and
                (compare.get("merge_base_commit") or {}).get("sha") == sha,
                "source not reachable from current research branch")
    commit = api.get("/commits/" + sha)
    require(commit.get("sha") == sha, "source commit mismatch")
    trailer = "Vincent-Review: " + c["notebook"] + " " + c["notebook_sha256"]
    message = (commit.get("commit") or {}).get("message", "")
    require(isinstance(message, str) and message.splitlines().count(trailer) == 1,
            "exact review trailer absent")
    raw = api.file(c["notebook"], sha)
    require(raw.startswith(b"# Databricks notebook source\n") and
            hashlib.sha256(raw).hexdigest() == c["notebook_sha256"],
            "notebook source hash or header mismatch")
    ci_check(api, c["review_run"], sha, branch, REVIEW)
    ci_check(api, c["contract_run"], sha, branch, c["contract_workflow"])


def read_manifest(api, head, track, seeds):
    try:
        raw = api.file(MANIFEST, head, 16_384)
    except Missing:
        return [declaration(c, track) for c in seeds if c.get("track") == track]
    try:
        obj = json.loads(raw)
    except ValueError:
        raise GateError("invalid milestone manifest JSON") from None
    require(isinstance(obj, dict) and set(obj) == {"schema", "milestones"}
            and obj["schema"] == 1 and isinstance(obj["milestones"], list)
            and len(obj["milestones"]) <= 4, "invalid milestone manifest")
    return [declaration(c, track) for c in obj["milestones"]]


def summarize_ci(api, branch, head):
    path = "/actions/runs?" + urlencode({"branch": branch, "event": "push",
                                         "head_sha": head, "per_page": 20})
    result = {"success": 0, "failed": 0, "pending": 0}
    for run in api.get(path).get("workflow_runs", [])[:20]:
        if run.get("head_sha") != head or run.get("head_branch") != branch:
            continue
        key = ("pending" if run.get("status") != "completed" else
               "success" if run.get("conclusion") == "success" else "failed")
        result[key] += 1
    return result


def scan(api, config):
    require(config.get("schema") == 1 and config.get("repository") == REPO,
            "invalid controller configuration")
    require(config.get("queue_issue") == 8, "unexpected queue issue")
    tracks = config["branches"]
    require(tracks == [{"track": "Unified", "ref": "research/vincent-unified"}],
            "only unified research is active")
    require(config["seed_milestones"] == [], "retired seeds prohibited")
    seeds = config["seed_milestones"]
    snapshot = {"schema": 1, "mode": "PUBLIC_EVIDENCE_ONLY",
                "branches": [], "milestones": [], "private_submission": False}
    seen = set()
    for item in tracks:
        track, branch = item["track"], item["ref"]
        row = {"track": track, "branch": branch}
        snapshot["branches"].append(row)
        try:
            head = api.get("/branches/" + quote(branch, safe=""))["commit"]["sha"]
        except Missing:
            row["status"] = "BRANCH_NOT_FOUND"
            continue
        except (GateError, KeyError, TypeError):
            row["status"] = "PUBLIC_API_HOLD"
            continue
        if not match(HEX40, head):
            row["status"] = "INVALID_HEAD"
            continue
        row["head"] = head
        try:
            row["ci_at_head"] = summarize_ci(api, branch, head)
            entries = read_manifest(api, head, track, seeds)
            row["status"] = "SCANNED"
        except (Missing, GateError, KeyError, TypeError, ValueError):
            row["status"] = "MANIFEST_OR_API_HOLD"
            continue
        for c in entries:
            result = dict(c)
            snapshot["milestones"].append(result)
            try:
                key = c["notebook_sha256"]
                require(key not in seen, "duplicate notebook content")
                seen.add(key)
                verify(api, c, branch, head)
                result["status"] = "PUBLIC_EVIDENCE_PASSED"
            except Missing:
                result["status"] = "HOLD"
                result["reason"] = "source or CI evidence unavailable"
            except GateError as e:
                result["status"] = "HOLD"
                result["reason"] = str(e)
            except (KeyError, TypeError, ValueError):
                result["status"] = "HOLD"
                result["reason"] = "invalid public evidence"
    # All private admission remains the responsibility of the authenticated
    # coordinator, even when all public checks pass.
    return snapshot


def issue_body(snapshot):
    return (MARKER + "\n"
            "Public engineering milestone queue (machine-managed). "
            "A passing row is **not** Databricks authorization. "
            "The authenticated coordinator must reconcile registries and prior "
            "receipts, confirm major scientific purpose, exact review digest, "
            "zero-cost CPU resources, isolation, and MCP prepare READY; submit "
            "once only. No private credentials, data, or weights belong here.\n\n"
            "Close this issue to stop queue publication. Branch manifests replace "
            "bootstrap entries, including an empty manifest after reconciliation.\n\n"
            "Public status:\n\n" + chr(96)*3 + "json\n" +
            json.dumps(snapshot, indent=2, sort_keys=True) + "\n" + chr(96)*3 + "\n")


def publish(api, number, snapshot):
    require(number == 8, "unexpected queue target")
    path = "/issues/" + str(number)
    issue = api.get(path)
    require(issue.get("title") == TITLE and
            str(issue.get("body", "")).startswith(MARKER), "queue ownership mismatch")
    if issue.get("state") != "open":
        return "PAUSED"
    body = issue_body(snapshot)
    if issue.get("body") == body:
        return "UNCHANGED"
    api.patch(path, {"body": body})
    return "UPDATED"


def create_intelligence_controller(solver, *, verifier=None, router=None, memory=None,
                                   coding_runner=None, state_dir=None):
    """Compose Vincent's existing engine with optional safe memory and coding capability.

    A caller must supply its already-authorized Backend. This factory never creates
    a model client, starts inference, dispatches a job, or changes the public scan.
    """
    from vincent.engine import IntelligenceEngine, UnifiedIntelligenceController

    engine = IntelligenceEngine(solver=solver, verifier=verifier, router=router, memory=memory)
    return UnifiedIntelligenceController(engine, coding_runner=coding_runner, state_dir=state_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=".github/vincent-research-queue.json")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if os.environ.get("GITHUB_REPOSITORY") != REPO:
        raise SystemExit("unexpected repository")
    if args.publish and (os.environ.get("GITHUB_REF") != "refs/heads/main" or
                         os.environ.get("GITHUB_EVENT_NAME") not in
                         ("schedule", "workflow_dispatch")):
        raise SystemExit("publication allowed only from default-branch scheduler")
    cfg = json.loads(Path(args.config).read_text())
    api = GitHub(os.environ.get("GITHUB_TOKEN"))
    result = scan(api, cfg)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.publish:
        print("queue publication:", publish(api, cfg["queue_issue"], result))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(issue_body(result))


if __name__ == "__main__":
    main()
