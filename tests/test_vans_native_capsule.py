"""Synthetic native campaign transport; no private data or provider access."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from experiments.vincent_unified.autonomous_capsule import pack,unpack
from experiments.vincent_unified.autonomous_native import NativeResearch,bind_plan
from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.test_engine import graph
from experiments.vincent_unified.scoped_snapshot import sha
from test_vans_native_research import cohort


class CampaignCapsule(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base=Path(d.name)
        self.root=self.base/"worker-one";self.root.mkdir(mode=0o700)
        self.transport=self.base/"transport";self.transport.mkdir(mode=0o700)
        self.dest=self.base/"worker-two"
        self.plan,self.rows=bind_plan(cohort(),parent="a"*64,source="b"*64,
            tokenizer="c"*64,seed=123,arms=[dict(rank=2,lr=.001),dict(rank=4,lr=.001)],
            steps=2,max_ticks=8,max_bytes=2**20,context=12,vocab=256,eos=2,generation_limit=4)
        self.pin=sha(self.plan)
        self.path=self.transport/"campaign.bin"

    def supervisor(self,root):
        return NativeResearch(root,self.plan,self.rows,
             lambda lr:Unified(graph(),root,lr=lr,chunk=4096),lambda:None)

    def make(self):
        initial=self.supervisor(self.root).tick()
        # An orphan from an interrupted attempt still consumes permanent budget.
        (self.root/("f"*32+".snapshot")).write_bytes(b"synthetic orphan")
        (self.root/("f"*32+".snapshot")).chmod(0o600)
        receipt=pack(self.root,self.path,plan=self.pin,previous=None,max_snapshot_bytes=2**20)
        return initial,receipt

    def restore(self,receipt,**overrides):
        opts=dict(expected=receipt["sha256"],plan=self.pin,previous=None,
                  expected_tick=1,max_snapshot_bytes=2**20)
        opts.update(overrides)
        return unpack(self.path,self.dest,**opts)

    def test_fresh_worker_resume_and_exact_state(self):
        j,r=self.make()
        self.assertEqual(r["snapshots"],2)
        same=self.supervisor(self.root).tick()
        expected=same["current"]["checkpoint"]["sha256"]
        shutil.rmtree(self.root)  # simulated source worker loss
        self.assertEqual(self.restore(r),j)
        self.assertTrue((self.dest/("f"*32+".snapshot")).exists())
        fresh=self.supervisor(self.dest).tick()
        self.assertEqual(fresh["current"]["step"],2)
        self.assertEqual(fresh["current"]["checkpoint"]["sha256"],expected)
        end=self.supervisor(self.dest).run(4)
        self.assertEqual(end["status"],"COMPLETE")
        self.assertFalse(end["promotion_allowed"])
        self.assertEqual(len(end["completed"]),2)
        print("CAPSULE_EVIDENCE",json.dumps(dict(bytes=r["bytes"],snapshots=r["snapshots"],
              exact_next_snapshot=True,complete=end["status"],ticks=end["ticks"])))

    def test_tamper_wrong_pin_stale_cursor_and_no_overwrite(self):
        j,r=self.make()
        for opts in (dict(previous="d"*64),dict(expected_tick=2),dict(plan="e"*64),
                     dict(max_snapshot_bytes=100)):
            with self.assertRaises(ValueError):self.restore(r,**opts)
            self.assertFalse(self.dest.exists())
        self.restore(r)
        with self.assertRaises(ValueError):self.restore(r)
        shutil.rmtree(self.dest)
        with self.path.open("r+b") as f:
            f.seek(-1,2);c=f.read(1);f.seek(-1,2);f.write(bytes([c[0]^1]))
        with self.assertRaisesRegex(ValueError,"integrity"):self.restore(r)
        self.assertFalse(self.dest.exists())

    def test_missing_referenced_state_and_orphan_budget_fail(self):
        j,r=self.make()
        (self.root/j["current"]["checkpoint"]["file"]).unlink()
        with self.assertRaisesRegex(ValueError,"reference"):
            pack(self.root,self.transport/"bad.bin",plan=self.pin,previous=None,max_snapshot_bytes=2**20)
        self.assertFalse((self.transport/"bad.bin").exists())

    def test_noncanonical_orphan_rejected(self):
        self.supervisor(self.root).tick()
        (self.root/"unexpected.snapshot").write_bytes(b"must not omit")
        with self.assertRaisesRegex(ValueError,"unrecognized"):
            pack(self.root,self.path,plan=self.pin,previous=None,max_snapshot_bytes=2**20)
