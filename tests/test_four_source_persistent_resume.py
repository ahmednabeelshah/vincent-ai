"""Offline interrupted range and converted tensor resume regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_four_source_streaming import MODULES, REPO, SHARD
from test_four_source_migration import _build_mock_fetcher
import test_four_source_migration as migration_fixture

class PersistentResumeTests(unittest.TestCase):
    def test_interrupted_range_restarts_only_missing_chunks(self):
        for m in MODULES[:2]:
            rev=m.APPROVED_SOURCES[REPO]
            payload=bytes(range(40))
            fetch=_build_mock_fetcher({(REPO,rev):{SHARD:payload}})
            with tempfile.TemporaryDirectory() as td, patch.object(m,"_RESUME_CHUNK_BYTES",8):
                directory=Path(td)
                x=m.StrictHFExtractor(budget_bytes=19,fetcher=fetch)
                x.resume_dir=directory
                with self.assertRaises(m.DownloadBudgetExceeded):
                    x.fetch_range(REPO,rev,SHARD,0,32)
                self.assertEqual(x.used_bytes,16)
                self.assertEqual(x.range_bytes_persisted,16)
                self.assertEqual(len(list(directory.glob("*.range"))),2)
                y=m.StrictHFExtractor(budget_bytes=16,fetcher=fetch)
                y.resume_dir=directory
                self.assertEqual(y.fetch_range(REPO,rev,SHARD,0,32),payload[:32])
                self.assertEqual((y.used_bytes,y.range_bytes_reused,y.requests),(16,16,2))
                z=m.StrictHFExtractor(budget_bytes=1,fetcher=fetch)
                z.resume_dir=directory
                self.assertEqual(z.fetch_range(REPO,rev,SHARD,0,32),payload[:32])
                self.assertEqual(z.used_bytes,0)
                p=next(directory.glob("*.range"))
                b=p.read_bytes(); p.write_bytes(b[:-1]+bytes([b[-1]^1]))
                with self.assertRaisesRegex(ValueError,"SHA-256/identity"):
                    z.fetch_range(REPO,rev,SHARD,0,32)

    def test_completed_tensor_receipt_resume_preserves_three_slots(self):
        fixture=migration_fixture.TestStandaloneNotebookRegression()
        for m in MODULES[:2]:
            with tempfile.TemporaryDirectory() as td:
                parent,stage,publish=(Path(td)/n for n in ("parent","stage","publish"))
                digest,_=fixture._build_27_slot_56_exp_synthetic_parent(parent)
                fetch=_build_mock_fetcher(fixture._build_large_mock_hf_repos())
                kw=dict(mode="extract_only",parent_dir=parent,stage_dir=stage,publish_dir=publish,
                        expected_parent_sha=digest,strict_counts=False,fetcher=fetch)
                first=m.run_migration(max_slots=3,**kw)
                self.assertEqual(len(first["overlays"]),3)
                initial={p.name:p.read_bytes() for p in stage.glob("overlay*")}
                saved=m._save_completed_tensor
                def interrupt(*args,**kwargs):
                    saved(*args,**kwargs)
                    raise m.DownloadBudgetExceeded("synthetic interruption after tensor commit")
                with patch.object(m,"_save_completed_tensor",side_effect=interrupt):
                    second=m.run_migration(max_slots=1,**kw)
                self.assertEqual(len(second["overlays"]),3)
                self.assertEqual(second["errors"],[])
                self.assertTrue(second["budget_exhausted"])
                self.assertEqual(len(list(stage.glob("_tensor_resume_v1/*/*/tensor_receipt.json"))),1)
                with patch.object(m.StrictHFExtractor,"extract_slice",side_effect=AssertionError("already converted")):
                    third=m.run_migration(max_slots=1,**kw)
                self.assertEqual(third["errors"],[])
                self.assertEqual(len(third["overlays"]),4)
                self.assertEqual(third["tensor_resume_hits"],1)
                self.assertEqual(third["bytes_downloaded"],0)
                for n,b in initial.items():
                    self.assertEqual((stage/n).read_bytes(),b)
                self.assertFalse(publish.exists())
                self.assertEqual(m.sha256_file(parent/"provenance_manifest.json"),digest)

    def test_tensor_receipt_tampering_is_rejected(self):
        for m in MODULES[:2]:
            with tempfile.TemporaryDirectory() as td:
                directory=Path(td)
                old=b"abcd"; new=b"efgh"
                records={"x":{"shape":[1],"dtype":"F32","old_sha256":m.sha256_bytes(old),"new_sha256":m.sha256_bytes(new)}}
                m._save_completed_tensor(directory,"identity",{"x":([1],"F32",new)},records)
                self.assertEqual(m._load_completed_tensor(directory,"identity",{"x":([1],"F32")},lambda k:([1],"F32",old))[0]["x"][2],new)
                p=directory/"tensor_receipt.json"
                receipt=json.loads(p.read_text()); receipt["records"]["x"]["source_key"]="tampered"; p.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError,"receipt metadata"):
                    m._load_completed_tensor(directory,"identity",{"x":([1],"F32")},lambda k:([1],"F32",old))

if __name__=="__main__": unittest.main()
