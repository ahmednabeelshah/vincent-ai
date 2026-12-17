"""Bounded live transport smoke for the owner's existing private notebook.
No actual model, optimizer execution, volume mutation, or production admission.
The synthetic release is deliberately permanent, labeled, and idempotent.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import checkpoint_custody as c
from .github_journal import GitHubStore, API

SOURCE = "83f6cd2f1193c182c3eaa627c33dae37fbde875b"
BINDING = c.sha(b"Vincent synthetic transport smoke v1")
DATA = b"VINcent synthetic checkpoint transport test only\n" * 8
CAP = 64 * 1024


class SmokeStore(GitHubStore):
    """No production admission is asserted; only this fixed synthetic payload."""
    def __init__(self, secret_reader):
        c.private_scope()
        c.require(Path("/Volumes/workspace/default/vincent_checkpoints").is_dir(),
                  "private Databricks volume required")
        import requests
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": "Bearer " + secret_reader("vincent-backup","github-token"),
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"})
        self.binding, self.source = BINDING, SOURCE
        self.remaining = CAP
        self.active = self.doc = self.rel = None
        self.assets = {}
        self.check_repo()

    def mkdir(self, identity):
        self._identity(identity)
        if self.rel is None:
            r = self._json("POST", API+"/releases", json={
                "tag_name":self.tag(1,identity), "draft":True,
                "name":"SYNTHETIC checkpoint transport smoke — NOT A MODEL",
                "body":"Fixed tiny fixture; never use for model training or promotion."})
            c.require(r.get("draft") is True and r.get("tag_name")==self.tag(1,identity),
                      "draft mismatch")
            self._load(r)

    def write(self, identity, name, stream):
        c.require(self.doc == fixture_doc and identity == c.validate(fixture_doc),
                  "fixture identity only")
        super().write(identity,name,stream)


def run(secret_reader):
    global fixture_doc
    with TemporaryDirectory(prefix="vincent-live-smoke-") as tmp:
        root=Path(tmp)
        p=root/"fixture"
        p.mkdir()
        name="part-0000.safetensors"
        (p/name).write_bytes(DATA)
        raw=c.encoded({"identity":BINDING,"step":1,
                       "files":{name:[len(DATA),c.sha(DATA)]}})
        (p/"manifest.json").write_bytes(raw)
        (p/"COMPLETE").write_text(c.sha(raw))
        fixture_doc=c.journal_manifest(p,SOURCE)
        first=SmokeStore(secret_reader)
        try:
            identity=first.publish(p,fixture_doc)
            asset_ids={n:a["id"] for n,a in first.assets.items()}
            rid=first.rel["id"]
            c.require(first.publish(p,fixture_doc)==identity and
                      asset_ids=={n:a["id"] for n,a in first.assets.items()},
                      "duplicate publication")
        finally:
            first.close()
        second=SmokeStore(secret_reader)
        try:
            class FixtureJournal:
                path=root/"restore"
                def verify(self,trainer,folder):
                    c.require(c.journal_manifest(folder,SOURCE)==fixture_doc and
                              (folder/name).read_bytes()==DATA, "restored bytes mismatch")
            journal=FixtureJournal()
            journal.path.mkdir()
            c.require(second.restore_latest(journal,None)==(1,identity),
                      "automatic discovery or recovery failed")
            print(json.dumps({"status":"LIVE_TRANSPORT_SMOKE_PASS",
                              "release_id":rid,"checkpoint_id":identity,
                              "idempotent":True,"restored_exact":True,
                              "immutable":True,"actual_model":False,
                              "optimizer_restore_tested":False}))
        finally:
            second.close()
