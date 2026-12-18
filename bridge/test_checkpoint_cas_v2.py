"""Synthetic CAS protocol contracts (no credentials, weights or provider calls)."""
import json
from pathlib import Path
import tempfile
import unittest
from . import checkpoint_cas_v2 as c

BINDING = "b" * 64
PARENT = "a" * 64
SOURCE = "c" * 40
ARGS = dict(binding=BINDING, parent=PARENT, source=SOURCE)


def budget(**kwargs):
    limits = dict(storage=512 << 20, transfer=1024 << 20, objects=1000,
                  manifest=4 << 20, scratch=512 << 20)
    return c.Budget(**(limits | kwargs))


class CAS(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = c.PosixStore(self.root / "store")

    def generation(self, step, change=b"a"):
        p = self.root / f"g-{step:012d}-{'a'*32}"
        p.mkdir()
        # Same first chunk between versions; distinct tail. Synthetic bytes, not model.
        data = b"s" * c.CHUNK + change * 101
        name = "part-0000.safetensors"
        (p / name).write_bytes(data)
        doc = dict(identity=BINDING, step=step, files={name: [len(data), c.digest(data)]})
        raw = c.canonical(doc)
        (p / "manifest.json").write_bytes(raw)
        (p / "COMPLETE").write_text(c.digest(raw))
        return p

    def publish(self, folder, previous=None, **kw):
        return c.publish(self.store, folder, previous=previous, budget=kw.pop("budget", budget()),
                         **ARGS, **kw)

    def test_dedup_interruption_resume_and_rollback(self):
        one, two = self.generation(1), self.generation(2, b"z")
        id1, a = self.publish(one)
        # Fail before publication after every blob has been written.
        class Interrupted(Exception): pass
        def fault(stage, _):
            if stage == "before_manifest":
                raise Interrupted
        with self.assertRaises(Interrupted):
            self.publish(two, id1, fault=fault)
        self.assertEqual(len(list((self.store.root/"commits").iterdir())), 1)
        id2, b = self.publish(two, id1)
        self.assertEqual(b["new_payload_bytes"], 0)
        self.assertGreater(b["reused_chunks"], 0)
        self.assertEqual(self.publish(two, id1)[0], id2)
        out, doc = c.restore(self.store, id2, self.root/"restore", budget=budget(), **ARGS)
        self.assertEqual({f.name:f.read_bytes() for f in out.iterdir()},
                         {f.name:f.read_bytes() for f in two.iterdir()})
        changed = doc["files"]["part-0000.safetensors"]["chunks"][-1]
        self.store.path("chunks", changed).write_bytes(b"!"*101)
        out, doc, bad = c.restore_first(self.store, [id2,id1], self.root/"fallback",
                                        budget=budget(), **ARGS)
        self.assertEqual(bad, [id2])
        self.assertEqual(doc["step"], 1)
        self.assertEqual((out/"part-0000.safetensors").read_bytes(), (one/"part-0000.safetensors").read_bytes())
        self.assertEqual(len(list((self.store.root/"commits").iterdir())), 2)
        print("CAS_PROTOCOL",json.dumps(dict(first=a,resume=b,rollback_step=doc["step"],
                                              actual_weights=False),sort_keys=True))

    def test_capacity_before_mutation(self):
        one = self.generation(1)
        for b in (budget(storage=1), budget(transfer=1), budget(objects=1),budget(manifest=10)):
            with self.assertRaises(c.Capacity):
                self.publish(one,budget=b)
            self.assertEqual(list((self.store.root/"chunks").iterdir()),[])
        key,_=self.publish(one)
        with self.assertRaises(c.Capacity):
            c.restore_first(self.store,[key],self.root/"small",budget=budget(scratch=1),**ARGS)

    def test_immutable_manifest_and_parent_and_bad_source(self):
        one = self.generation(1)
        key,_=self.publish(one)
        with self.assertRaises(c.Integrity):
            c.restore(self.store,key,self.root/"foreign",binding="f"*64,parent=PARENT,source=SOURCE,budget=budget())
        with self.assertRaises(c.Integrity):
            self.publish(one,key)
        (one/"part-0000.safetensors").write_bytes(b"corrupt")
        with self.assertRaises(c.Integrity):
            self.publish(one)
        self.assertEqual(len(list((self.store.root/"commits").iterdir())),1)

    def test_no_silent_restart(self):
        with self.assertRaises(c.Integrity):
            c.restore_first(self.store,["f"*64],self.root/"none",budget=budget(),**ARGS)

    def test_no_global_two_gib_schema_limit(self):
        # Metadata only: 3GiB logical file, 384 repeated segments, no allocation.
        doc = dict(version=2,binding=BINDING,parent=PARENT,source=SOURCE,step=1,
                   previous=None,chunk_bytes=c.CHUNK,files={
                       "part-0000.safetensors":dict(size=3<<30,sha256="d"*64,chunks=["e"*64]*384),
                       "manifest.json":dict(size=100,sha256="f"*64,chunks=["f"*64]),
                       "COMPLETE":dict(size=64,sha256="a"*64,chunks=["a"*64])})
        self.assertEqual(c.validate(doc)["e"*64],c.CHUNK)
