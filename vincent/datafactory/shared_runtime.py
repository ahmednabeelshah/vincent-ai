"""Shared Inferaft admission and global prompt claims. No API key is stored here."""
from __future__ import annotations
import base64, hashlib, json, os, re, time, unicodedata, uuid
import urllib.request, urllib.error, urllib.parse
from pathlib import Path

DAY, FIVE = 86400, 18000
CODING, TOTAL = (5_000_000, 2_000_000), (10_000_000, 4_000_000)
STATE_BRANCH = "research/inferaft-frontier-shared-state"
QUOTA_FILE = "frontier_quota_v1.json"

class AdmissionError(RuntimeError): pass

def enabled():
    return os.getenv("VINCENT_SHARED_QUOTA_ENABLED") == "true"

class GitCAS:
    """Contents API compare-and-swap, not a runner-local lock or Actions cache."""
    def __init__(self, repo=None, token=None):
        self.repo = repo or os.environ.get("GITHUB_REPOSITORY", "")
        self.token = token or os.environ.get("GITHUB_TOKEN", "")
        if self.repo != "ahmednabeelshah/vincent-ai" or not self.token:
            raise AdmissionError("shared state credentials unavailable")
    def _request(self, path, payload=None):
        url = ("https://api.github.com/repos/" + self.repo + "/contents/" +
               urllib.parse.quote(path, safe="/"))
        if payload is None:
            url += "?ref=" + urllib.parse.quote(STATE_BRANCH, safe="")
        body = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(url, data=body, method="GET" if body is None else "PUT",
            headers={"Authorization": "Bearer " + self.token, "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json", "User-Agent": "vincent-shared-frontier"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.load(r)
    def change(self, path, fn, *, create=False):
        for attempt in range(5):
            try:
                obj = self._request(path)
                old = json.loads(base64.b64decode(obj["content"]))
                sha = obj["sha"]
            except urllib.error.HTTPError as e:
                if not create or e.code != 404:
                    raise AdmissionError("shared state unavailable") from None
                old, sha = {}, None
            except Exception:
                raise AdmissionError("invalid shared state") from None
            new, result = fn(old)
            if new == old:
                return result
            data = {"branch": STATE_BRANCH, "message": "Record frontier admission state",
                    "content": base64.b64encode(json.dumps(new, separators=(",", ":"), allow_nan=False).encode()).decode()}
            if sha:
                data["sha"] = sha
            try:
                self._request(path, data)
                return result
            except urllib.error.HTTPError as e:
                if e.code not in (409, 422):
                    raise AdmissionError("shared state write rejected") from None
                time.sleep(.15 * (attempt+1))
            except Exception:
                # Ambiguous write: do not send the model request. A successful
                # reservation may remain charged, which is safer than replay.
                raise AdmissionError("ambiguous shared state write") from None
        raise AdmissionError("shared state contention")

def _int(n):
    if type(n) is not int or n < 0:
        raise AdmissionError("invalid token count")
    return n

def estimate(payload):
    # Conservative UTF-8 byte bound rather than characters/3; reserve full output.
    # Extra margin for provider message framing. Never silently shrink max_tokens.
    cap = _int(payload.get("max_tokens"))
    if cap == 0:
        raise AdmissionError("missing explicit output cap")
    return len(json.dumps(payload, ensure_ascii=False).encode()) + cap + 4096

class SharedQuota:
    def __init__(self, store=None, clock=time.time):
        self.store, self.clock = store or GitCAS(), clock
    def reserve(self, consumer, payload):
        if consumer not in ("coding", "teacher", "dataset"):
            raise AdmissionError("unknown consumer")
        n, rid, now = estimate(payload), uuid.uuid4().hex, int(self.clock())
        def change(old):
            p = old.get("policy", {})
            if (old.get("schema") != 1 or old.get("blocked") or
                p.get("free_only_confirmed") is not True or p.get("exclusive_account_confirmed") is not True or
                not (_int(p.get("ready_after")) <= now < _int(p.get("expires_at")))):
                raise AdmissionError("free quota/account cutover not confirmed")
            entries = old["entries"]
            if not isinstance(entries, list):
                raise AdmissionError("invalid entries")
            # Unsettled requests stay charged indefinitely until reconciled.
            active = [e for e in entries if e["state"] == "reserved" or now-_int(e["at"]) < DAY]
            for w, total, coding, external in zip((DAY,FIVE),TOTAL,CODING,("external_day_upper","external_5h_upper")):
                relevant = [e for e in active if e["state"] == "reserved" or now-_int(e["at"]) < w]
                for e in relevant:
                    if e["state"] not in ("reserved","settled") or e["consumer"] not in ("coding","teacher","dataset"):
                        raise AdmissionError("invalid entry")
                code = sum(_int(e["tokens"]) for e in relevant if e["consumer"]=="coding")
                other = sum(_int(e["tokens"]) for e in relevant if e["consumer"]!="coding")
                ext = _int(p[external])
                # Ring-fence the entire coding allocation even if currently unused.
                if consumer == "coding":
                    if code+n > coding or code+other+ext+n > total:
                        raise AdmissionError("coding allocation exhausted")
                elif other+ext+n > total-coding:
                    raise AdmissionError("teacher/dataset surplus exhausted")
            entry = {"id":rid,"consumer":consumer,"tokens":n,"at":now,"state":"reserved"}
            return {**old,"entries":active+[entry]}, rid
        return self.store.change(QUOTA_FILE, change)
    def finish(self, rid, usage=None, *, billing=False):
        now = int(self.clock())
        def change(old):
            entries = [dict(x) for x in old["entries"]]
            rows = [e for e in entries if e["id"] == rid]
            if len(rows)!=1: raise AdmissionError("unknown reservation")
            e = rows[0]
            blocked = old.get("blocked",False) or billing
            if e["state"]=="reserved":
                if usage is None:
                    # Terminal response without usable usage: charge full reservation.
                    actual = e["tokens"]
                else:
                    actual = _int(usage)
                    if actual > e["tokens"]: blocked=True
                e.update(state="settled", tokens=actual, at=now)
            return {**old,"entries":entries,"blocked":blocked}, None
        self.store.change(QUOTA_FILE, change)
    def invoke(self, consumer, payload, call):
        rid = self.reserve(consumer,payload)
        try:
            result = call()
        except Exception as e:
            # Unknown transport outcome remains reserved; never refund blindly.
            if getattr(e,"code",None)=="BILLING_REQUIRED" or getattr(e,"code",None)==402 or getattr(e,"status_code",None)==402:
                self.finish(rid,None,billing=True)
            elif getattr(e,"status_code",None) in (400,401,403,404,422,429) or getattr(e,"code",None) in (400,401,403,404,422,429):
                self.finish(rid,None)
            raise
        data = result[0] if isinstance(result,tuple) else result
        usage = data.get("usage") or {}
        n = usage.get("total_tokens")
        a,b = usage.get("prompt_tokens"),usage.get("completion_tokens")
        if type(a) is int and type(b) is int and a>=0 and b>=0:
            n = max(n if type(n) is int else 0,a+b)
        if type(n) is not int or n<=0: n=None
        self.finish(rid,n)
        return result

def normalize(prompt):
    return " ".join(unicodedata.normalize("NFKC",prompt).casefold().split())
def fingerprints(prompt):
    norm=normalize(prompt)
    skel=re.sub(r"-?\d+(?:\.\d+)?","<NUM>",norm)
    skel=re.sub(r"\[[^\]]{1,120}\]","<LIST>",skel)
    return tuple(hashlib.sha256(s.encode()).hexdigest() for s in (norm,skel))

def historical(directory):
    """Seed from every immutable batch; reject missing/corrupt or altered input."""
    directory=Path(directory)
    manifest=json.loads((directory/"verification_manifest.json").read_text())
    known={x["file"]:x for x in manifest["batches"]}
    names={p.name for p in directory.glob("batch_*.jsonl") if re.fullmatch(r"batch_\d+\.jsonl",p.name)}
    if names != set(known) or not {f"batch_{i}.jsonl" for i in range(1,61)} <= names:
        raise AdmissionError("incomplete dataset inventory")
    exact,struct=set(),set()
    for name,meta in known.items():
        raw=(directory/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=meta["sha256"]:
            raise AdmissionError("historical batch hash mismatch")
        rows=raw.splitlines()
        if len(rows)!=meta["count"]: raise AdmissionError("batch count mismatch")
        for line in rows:
            row=json.loads(line)
            prompt=row.get("prompt") or row.get("problem")
            if not isinstance(prompt,str) or not prompt.strip():
                raise AdmissionError("missing historical prompt")
            e,s=fingerprints(prompt);exact.add(e);struct.add(s)
    return exact,struct

class Novelty:
    def __init__(self, directory, store=None):
        self.exact,self.struct=historical(directory)
        self.store=store or GitCAS()
    def claim(self,prompt):
        e,s=fingerprints(prompt)
        if e in self.exact or s in self.struct: return False
        # Same exact prompt always has same structural hash and shard. A claim
        # prevents cross-run and cross-consumer duplicates, even after crashes.
        def change(old):
            if s in old: return old,False
            return {**old,s:e},True
        ok=self.store.change("novelty/"+s[:3]+".json",change,create=True)
        if ok:self.exact.add(e);self.struct.add(s)
        return ok
    def filter_teacher(self,texts):
        accepted=[]
        for t in texts:
            m=re.match(r"\s*Problem:\s*(.+?)\s*Solution:\s*.+",t,flags=re.I|re.S)
            if m and self.claim(m.group(1)):
                accepted.append(t)
        return accepted
