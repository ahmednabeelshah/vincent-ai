"""Network-free fixtures for private backup transport."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from bridge import checkpoint_custody as c
from bridge.github_journal import GitHubStore, API, UPLOAD

class FakeStream:
    def __init__(self, data):
        self.raw = io.BytesIO(data)
    def close(self):
        self.raw.close()

class FixtureStore(GitHubStore):
    def __init__(self):
        self.binding, self.source = "a"*64, "b"*40
        self.remaining = 1024**2
        self.active = self.doc = self.rel = None
        self.assets = {}
        self.releases, self.payloads, self.by_release = [], {}, {}
        self.nextid = 1
        self.uploads = 0
    def check_repo(self):
        pass
    def _pages(self, url, limit=100):
        if url == API+"/releases":
            yield from [dict(r) for r in self.releases]
        else:
            rid = int(url.split("/")[-2])
            yield from [dict(a) for a in self.by_release[rid]]
    def _json(self, method, url, **kw):
        if method == "POST" and url == API+"/releases":
            r = dict(kw["json"], id=self.nextid, immutable=False)
            self.nextid += 1
            self.releases.append(r)
            self.by_release[r["id"]] = []
            return dict(r)
        if method == "POST" and url.startswith(UPLOAD):
            rid = int(url.split("/")[-2])
            data = kw["data"].read()
            name = kw["params"]["name"]
            a = dict(id=self.nextid, name=name, size=len(data), state="uploaded",
                     digest="sha256:"+c.sha(data))
            self.nextid += 1
            self.uploads += 1
            self.by_release[rid].append(a)
            self.payloads[a["id"]] = data
            return dict(a)
        if method == "PATCH":
            rid = int(url.split("/")[-1])
            r = next(r for r in self.releases if r["id"] == rid)
            r.update(draft=False, immutable=True)
            return dict(r)
        raise AssertionError("unexpected fixture request")
    def _request(self, method, url, **kw):
        if method != "GET" or not url.startswith(API+"/releases/assets/"):
            raise AssertionError("unexpected binary request")
        return FakeStream(self.payloads[int(url.split("/")[-1])])

def generation(path, binding):
    path.mkdir()
    raw = b"fixture weights and moments"
    name = "part-0000.safetensors"
    (path/name).write_bytes(raw)
    manifest = json.dumps({"identity":binding, "step":1,
                           "files":{name:[len(raw),c.sha(raw)]}}).encode()
    (path/"manifest.json").write_bytes(manifest)
    (path/"COMPLETE").write_text(c.sha(manifest))
    return path

class GitHubJournalTest(unittest.TestCase):
    def test_publish_readback_resume(self):
        store = FixtureStore()
        with TemporaryDirectory() as tmp:
            p = generation(Path(tmp)/"g", store.binding)
            doc = c.journal_manifest(p, store.source)
            i = store.publish(p, doc)
            self.assertEqual(c.verify(store,i),doc)
            count = store.uploads
            self.assertEqual(store.publish(p, doc),i)
            self.assertEqual(store.uploads,count)
            self.assertTrue(store.latest()[2]["immutable"])
    def test_interrupted_draft_and_fork(self):
        store = FixtureStore()
        with TemporaryDirectory() as tmp:
            p = generation(Path(tmp)/"g", store.binding)
            doc = c.journal_manifest(p, store.source)
            i = store.bind(doc)
            store.mkdir(i)
            with (p/"COMPLETE").open("rb") as f:
                store.write(i,"COMPLETE",f)
            self.assertTrue(store.latest()[2]["draft"])
            self.assertEqual(store.publish(p,doc),i)
            self.assertEqual(store.uploads,len(doc["files"])+1)
            with self.assertRaises(ValueError):
                store.bind(dict(doc,files=[dict(x,sha256="f"*64) if x["name"]=="COMPLETE" else x for x in doc["files"]]))
    def test_corruption_and_budget(self):
        store = FixtureStore()
        with TemporaryDirectory() as tmp:
            p = generation(Path(tmp)/"g", store.binding)
            doc = c.journal_manifest(p, store.source)
            i = store.publish(p,doc)
            a=store.assets["part-0000.safetensors"]
            store.payloads[a["id"]]=b"bad"
            with self.assertRaises(ValueError):
                c.verify(store,i)
            store.remaining=0
            with self.assertRaises(ValueError):
                store.read(i,"manifest.json")

if __name__ == "__main__":
    unittest.main()
