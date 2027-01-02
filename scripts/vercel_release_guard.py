"""Read-only Vincent release admission. Never creates or promotes a deployment.

Run from a full Git checkout of the reviewed main commit. VERCEL_TOKEN must
already be configured in an authorized private environment. No tokens printed.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

TEAM = "team_jDZZlJt09sSnPMnX29mBnOWI"
PROJECT = "prj_UHPvSVVwxqB6aYJ90hL7fUystdRF"
DOMAIN = "vincent-ai-henna.vercel.app"
TEAM_BUDGET = 80
PROJECT_BUDGET = 2
DAY_MS = 86400000
SHA = re.compile(r"[0-9a-f]{40}")
RUNTIME_ROOTS = {"orchestrator.py", "memory_store.py", "native_runtime.py",
                 "requirements.txt", "pyproject.toml", "uv.lock", "poetry.lock",
                 "Pipfile", "Pipfile.lock", "runtime.txt", ".python-version",
                 ".vercelignore", "package.json", "package-lock.json",
                 "pnpm-lock.yaml", "yarn.lock", "vercel.json",
                 "data/verified_experiences.jsonl"}

class Blocked(Exception):
    pass

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)

def commit(ref):
    return git("rev-parse", "--verify", ref+"^{commit}").decode().strip()

def config_at(ref):
    return json.loads(git("show", ref+":vercel.json"))

def fingerprint(ref):
    ref = commit(ref)
    cfg = config_at(ref)
    # Current app's reviewed dependency closure. Reject unreviewed build layouts.
    builds = cfg.get("builds", [])
    if len(builds)!=1 or builds[0].get("src")!="api/index.py" or builds[0].get("use")!="@vercel/python":
        raise Blocked("Unreviewed application build layout")
    allowed = {"orchestrator.py", "memory_store.py", "native_runtime.py", "web/**"}
    includes = set(builds[0].get("config", {}).get("includeFiles", []))
    if not includes.issubset(allowed):
        raise Blocked("Review expanded runtime dependency closure first")
    # Git trigger policy is not application behavior.
    cfg.pop("git", None)
    cfg.pop("github", None)
    h = hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(",",":")).encode())
    records = git("ls-tree","-r","-z",ref).split(b"\0")
    native = "native_runtime.py" in includes
    paths = set()
    for record in records:
        if not record:
            continue
        meta, rawpath = record.split(b"\t",1)
        path = rawpath.decode("utf-8")
        paths.add(path)
        if path == "vercel.json":
            continue
        # Include native package/config/data closure conservatively if enabled.
        if (path in RUNTIME_ROOTS or path.startswith(("api/","web/"))
                or path.startswith("requirements-") and path.endswith(".txt")
                or native and path.startswith(("vincent/","configs/","data/"))):
            h.update(record+b"\0")
    if not {"api/index.py","orchestrator.py","memory_store.py","requirements.txt"}.issubset(paths):
        raise Blocked("Incomplete runtime source")
    return h.hexdigest()

def read_api(path, **query):
    token = os.environ.get("VERCEL_TOKEN")
    if not token:
        raise Blocked("Authorized Vercel read token unavailable")
    url = "https://api.vercel.com"+path+"?"+urlencode({"teamId":TEAM,**query})
    req = Request(url,headers={"Authorization":"Bearer "+token,"Accept":"application/json"})
    try:
        with urlopen(req,timeout=20) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, ValueError):
        raise Blocked("Vercel history or alias read failed; no release allowed") from None

def history(now):
    rows=[]
    cursor=None
    seen=set()
    while True:
        args={"since":now-DAY_MS,"until":cursor or now,"limit":100}
        page=read_api("/v6/deployments",**args)
        records=page.get("deployments")
        if not isinstance(records,list) or not isinstance(page.get("pagination"),dict):
            raise Blocked("Incomplete deployment history")
        for row in records:
            identifier=row.get("uid") or row.get("id")
            if not identifier or type(row.get("created")) is not int or not row.get("name"):
                raise Blocked("Malformed deployment history")
            if identifier not in seen:
                seen.add(identifier)
                rows.append(row)
        next_cursor=page["pagination"].get("next")
        if next_cursor is None:
            return rows
        if type(next_cursor) is not int or next_cursor >= (cursor or now):
            raise Blocked("Ambiguous history pagination")
        cursor=next_cursor
        if len(rows)>=TEAM_BUDGET:
            return rows # Enough evidence to deny; no need to page farther.

def evaluate(candidate_hash, live_hash, rows, now):
    if candidate_hash == live_hash:
        raise Blocked("Application source unchanged; no deployment")
    recent=[r for r in rows if now-DAY_MS <= r["created"] <= now]
    vincent=[r for r in recent if r["name"]=="vincent-ai"]
    if len(recent)>=TEAM_BUDGET:
        raise Blocked("Shared 24-hour deployment reserve reached")
    if len(vincent)>=PROJECT_BUDGET:
        raise Blocked("Vincent 24-hour release cap reached")
    if any(r.get("state") in {"BUILDING","QUEUED","INITIALIZING"} for r in vincent):
        raise Blocked("Vincent deployment already in flight")
    return {"decision":"ELIGIBLE_FOR_OWNER_REVIEW","team_count":len(recent),
            "vincent_count":len(vincent),"team_cap":TEAM_BUDGET,
            "vincent_cap":PROJECT_BUDGET}

def check(candidate):
    if not SHA.fullmatch(candidate) or candidate != commit("HEAD") or candidate != commit("origin/main"):
        raise Blocked("Only exact reviewed origin/main HEAD may be considered")
    if config_at(candidate).get("git",{}).get("deploymentEnabled") is not False:
        raise Blocked("Automatic deployment lock missing")
    alias = read_api("/v4/aliases/"+quote(DOMAIN,safe=""))
    depid=alias.get("deploymentId") or (alias.get("deployment") or {}).get("id")
    if not depid:
        raise Blocked("Live production alias unresolved")
    live=read_api("/v13/deployments/"+quote(depid,safe=""))
    if live.get("projectId") != PROJECT or live.get("target")!="production" or live.get("readyState")!="READY":
        raise Blocked("Live production identity not verified")
    meta=live.get("meta") or {}
    live_ref=meta.get("githubCommitSha")
    if not isinstance(live_ref,str) or not SHA.fullmatch(live_ref):
        raise Blocked("Live production source SHA unavailable")
    now=int(time.time()*1000)
    candidate_hash=fingerprint(candidate)
    live_hash=fingerprint(live_ref)
    rows=history(now)
    result=evaluate(candidate_hash,live_hash,rows,now)
    # Reject same application inputs as any recent known production attempt,
    # including failed/canceled attempts. Retry needs an explicit incident review.
    for row in rows:
        if row["name"]=="vincent-ai" and row.get("target")=="production":
            ref=(row.get("meta") or {}).get("githubCommitSha")
            if not isinstance(ref,str) or not SHA.fullmatch(ref):
                raise Blocked("Recent production attempt has unknown source")
            if fingerprint(ref)==candidate_hash:
                raise Blocked("Duplicate recent production source")
    result.update(candidate=candidate,live_deployment=depid,live_commit=live_ref,
                  source_fingerprint=candidate_hash,checked_at_ms=now,
                  expires_at_ms=now+60000,creates_deployment=False)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate",required=True)
    args=parser.parse_args()
    try:
        print(json.dumps(check(args.candidate),sort_keys=True))
    except (Blocked, subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError):
        # Do not disclose upstream response bodies, credentials or source content.
        exc=sys.exc_info()[1]
        reason=str(exc) if isinstance(exc,Blocked) else "Release evidence unavailable or invalid"
        print(json.dumps({"decision":"BLOCKED","reason":reason,"creates_deployment":False}))
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
