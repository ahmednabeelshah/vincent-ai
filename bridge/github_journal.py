"""Private GitHub Releases transport for admitted, native training journals.

Only Databricks private CPU callers may construct the store. No public CI,
no credentials on disk, no overwrite/delete, no Actions, no model promotion.
"""
import io
import os
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from . import checkpoint_custody as c

API = "https://api.github.com/repos/ahmednabeelshah/vincent-checkpoints"
UPLOAD = "https://uploads.github.com/repos/ahmednabeelshah/vincent-checkpoints"
REPO_ID = 1498863129
TAG = re.compile(r"journal-v1-([a-f0-9]{64})-([a-f0-9]{40})-([0-9]{12})-([a-f0-9]{64})")
MAX_PAGES = 100


class Stream:
    def __init__(self, response):
        self.response = response
    def read(self, size=-1):
        try:
            return self.response.raw.read(size)
        except Exception:
            raise RuntimeError('GitHub binary read interrupted; retry same checkpoint') from None
    def close(self):
        self.response.close()


class GitHubStore:
    """One writer per training identity, enforced by the caller's private lease."""
    def __init__(self, binding, source, admission, secret_reader):
        c.private_scope()
        c.require(c.HEX.fullmatch(binding) and c.COMMIT.fullmatch(source), "invalid backup identity")
        c.require(admission.get("repository_id") == REPO_ID
                  and admission.get("zero_incremental_cost_verified") is True
                  and admission.get("provider_hard_no_paid_verified") is True
                  and admission.get("immutable_releases_verified") is True
                  and admission.get("single_writer_verified") is True
                  and type(admission.get("remaining_transfer_bytes")) is int
                  and admission["remaining_transfer_bytes"] > 0
                  and isinstance(admission.get("evidence"), str)
                  and len(admission["evidence"].strip()) >= 12,
                  "private GitHub admission required")
        import requests
        token = secret_reader("vincent-backup", "github-token")
        c.require(isinstance(token, str) and len(token) > 20, "missing backup credential")
        self.s = requests.Session()
        self.s.trust_env = False
        self.s.headers.update({"Authorization": "Bearer " + token,
                               "Accept": "application/vnd.github+json",
                               "X-GitHub-Api-Version": "2022-11-28"})
        self.binding, self.source = binding, source
        self.remaining = admission["remaining_transfer_bytes"]
        self.active = self.doc = self.rel = None
        self.assets = {}
        try:
            self.check_repo()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.s.headers.pop("Authorization", None)
        self.s.close()

    def _request(self, method, url, **kwargs):
        import requests
        try:
            r = self.s.request(method, url, timeout=(30, 300), **kwargs)
        except requests.RequestException:
            raise RuntimeError("GitHub transport failed; resume same checkpoint") from None
        if not r.ok or 300 <= r.status_code < 400:
            code = r.status_code
            r.close()
            raise RuntimeError("GitHub HTTP " + str(code))
        return r

    def _json(self, method, url, **kwargs):
        kwargs.setdefault('allow_redirects', False)
        with self._request(method, url, **kwargs) as r:
            return r.json()

    def _pages(self, url, limit=MAX_PAGES):
        for page in range(1, limit+1):
            rows = self._json("GET", url, params={"per_page":100, "page":page})
            c.require(isinstance(rows, list) and len(rows) <= 100, "invalid inventory")
            yield from rows
            if len(rows) < 100:
                return
        raise ValueError("inventory bound; refusing incomplete discovery")

    def check_repo(self):
        r = self._json("GET", API)
        c.require(r.get("private") is True and r.get("id") == REPO_ID
                  and r.get("full_name") == "ahmednabeelshah/vincent-checkpoints"
                  and r.get("archived") is False, "private repository identity")

    def charge(self, n):
        c.require(type(n) is int and 0 <= n <= self.remaining, "transfer budget exhausted")
        self.remaining -= n

    def entries(self):
        out = []
        for r in self._pages(API+"/releases"):
            m = TAG.fullmatch(r.get("tag_name", ""))
            if m and m[1] == self.binding and m[2] == self.source:
                step = int(m[3])
                c.require(step > 0 and type(r.get("id")) is int, "invalid release")
                if not r.get("draft"):
                    c.require(r.get("immutable") is True, "mutable published checkpoint")
                out.append((step, m[4], r))
        c.require(len({(a,b) for a,b,_ in out}) == len(out), "duplicate release identity")
        for step in {a for a,_,_ in out}:
            c.require(sum(a == step for a,_,_ in out) == 1, "checkpoint fork")
        return sorted(out, key=lambda x: x[0])

    def latest(self):
        rows = self.entries()
        return rows[-1] if rows else None

    def _load(self, r):
        self.rel = r
        rows = list(self._pages(API+"/releases/"+str(r["id"])+"/assets", 4))
        self.assets = {a["name"]:a for a in rows}
        c.require(len(self.assets) == len(rows) <= 257, "asset inventory")
        c.require(all(n == c.MARKER or c.NAME.fullmatch(n) for n in self.assets), "foreign asset")

    def select(self, step, identity, r):
        c.require(r["tag_name"] == self.tag(step, identity), "release tag mismatch")
        self.active, self.doc = identity, None
        self._load(r)

    def tag(self, step, identity):
        c.require(type(step) is int and 0 < step < 10**12 and c.HEX.fullmatch(identity), "tag identity")
        return f"journal-v1-{self.binding}-{self.source}-{step:012d}-{identity}"

    def bind(self, doc):
        identity = c.validate(doc)
        c.require(doc["kind"] == "journal" and doc["source"] == self.source, "foreign source")
        self.check_repo()
        rows = self.entries()
        c.require(not rows or rows[-1][0] <= doc["step"], "refusing older publication")
        r = next((r for step, i, r in rows if i == identity and step == doc["step"]), None)
        c.require(not any(step == doc["step"] and i != identity for step,i,_ in rows), "checkpoint fork")
        self.active, self.doc = identity, doc
        self.rel, self.assets = None, {}
        if r is not None:
            self._load(r)
        c.require(set(self.assets) <= {f["name"] for f in doc["files"]}|{c.MARKER}, "foreign asset")
        return identity

    def _identity(self, identity):
        c.require(identity == self.active and c.HEX.fullmatch(identity), "unbound checkpoint")

    def mkdir(self, identity):
        self._identity(identity)
        c.require(self.doc is not None, "write not bound")
        if self.rel is None:
            r = self._json("POST", API+"/releases", json={
                "tag_name": self.tag(self.doc["step"], identity), "draft":True,
                "name":"Vincent training snapshot", "body":"Private verified state; not promoted."})
            c.require(r.get("draft") is True and r.get("tag_name")==self.tag(self.doc["step"],identity), "draft mismatch")
            self._load(r)

    def exists(self, identity, name):
        self._identity(identity)
        return name in self.assets

    def _spec(self, name):
        c.require(self.doc is not None, "no write document")
        if name == c.MARKER:
            raw = c.encoded(self.doc)
            return {"size":len(raw), "sha256":c.sha(raw)}
        return next(f for f in self.doc["files"] if f["name"] == name)

    def _asset(self, a, spec):
        c.require(a.get("state") == "uploaded" and type(a.get("id")) is int
                  and a.get("size") == spec["size"]
                  and a.get("digest") == "sha256:"+spec["sha256"], "remote asset mismatch")

    def write(self, identity, name, stream):
        self._identity(identity)
        c.require(self.rel is not None and self.rel["draft"] is True
                  and name not in self.assets, "immutable or existing asset")
        spec = self._spec(name)
        self.charge(spec["size"])
        a = self._json("POST", UPLOAD+"/releases/"+str(self.rel["id"])+"/assets",
                       params={"name":name}, headers={"Content-Type":"application/octet-stream",
                       "Content-Length":str(spec["size"])}, data=stream, allow_redirects=False)
        c.require(a.get("name") == name, "upload name")
        self._asset(a, spec)
        self.assets[name] = a

    def read(self, identity, name):
        self._identity(identity)
        a = self.assets[name]
        c.require(a.get("state") == "uploaded" and type(a.get("id")) is int
                  and type(a.get("size")) is int and 0 < a["size"] <= c.MAX_FILE, "invalid asset")
        if self.doc is not None:
            self._asset(a, self._spec(name))
        self.charge(a["size"])
        # requests removes Authorization on cross-host download redirects.
        r = self._request("GET", API+"/releases/assets/"+str(a["id"]),
                          headers={"Accept":"application/octet-stream"}, stream=True)
        return Stream(r)

    def publish(self, folder, doc):
        identity = self.bind(doc)
        # Existing custody protocol checks all local bytes and every remote part.
        c.publish(self, folder, doc)
        c.require(c.verify(self, identity) == doc, "GitHub readback mismatch")
        self.check_repo()
        if self.rel["draft"]:
            r = self._json("PATCH", API+"/releases/"+str(self.rel["id"]),
                           json={"draft":False, "make_latest":"false"})
            c.require(r.get("id") == self.rel["id"], "release mismatch")
            self.rel = r
        c.require(self.rel.get("draft") is False and self.rel.get("immutable") is True,
                  "checkpoint publication not immutable")
        return identity

    def restore_latest(self, journal, trainer):
        """Restore only the newest matching immutable snapshot, with native schema checks."""
        row = self.latest()
        if row is None:
            return None
        step, identity, r = row
        c.require(r.get("draft") is False, "newer incomplete backup; recover local writer first")
        self.select(step, identity, r)
        doc = c.read_marker(self, identity)
        c.require(doc["kind"] == "journal" and doc["source"] == self.source and doc["step"] == step,
                  "remote lineage mismatch")
        self.doc = doc
        c.require(set(self.assets) == {f["name"] for f in doc["files"]}|{c.MARKER}, "remote membership")
        target = journal.path / f"g-{step:012d}-{identity[:32]}"
        c.require(not target.exists(), "restore target already exists")
        with TemporaryDirectory(prefix=".github-recovery-", dir=journal.path) as tmp:
            path = Path(tmp)/target.name
            c.restore(self, identity, path)
            journal.verify(trainer, path)
            os.rename(path, target)
        return step, identity
