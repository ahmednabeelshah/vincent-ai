import json, tempfile, unittest
from pathlib import Path
from experiments.frontier_cpu.contracts import response_schema, safe_diagnostic, feasibility

class ResponseContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        (self.root/"a.py").write_text("x=1\n")
        (self.root/"nested").mkdir()
        (self.root/"nested"/"b.py").write_text("y=1\n")
        self.allowed=["a.py","nested/b.py"]
    def tearDown(self): self.tmp.cleanup()
    def envelope(self,content): return {"message":{"content":content}}
    def check(self,value,stage): self.assertEqual(safe_diagnostic(value,self.root,self.allowed)["stage"],stage)
    def test_valid(self):
        self.check(self.envelope('{"files":{"a.py":"x=2"}}'),"validated_candidate_not_executed")
        self.assertEqual((self.root/"a.py").read_text(),"x=1\n")
    def test_missing_message(self): self.check({},"missing_message")
    def test_missing_content(self): self.check({"message":{}},"missing_content")
    def test_missing_files(self): self.check(self.envelope('{"a.py":"x=2"}'),"missing_files")
    def test_invalid_json(self): self.check(self.envelope('not json'),"invalid_json")
    def test_duplicate(self): self.check(self.envelope('{"files":{"a.py":"x=1","a.py":"x=2"}}'),"duplicate_json_key")
    def test_unapproved(self): self.check(self.envelope('{"files":{"../a.py":"x=2"}}'),"unapproved_path")
    def test_invalid_code(self): self.check(self.envelope('{"files":{"a.py":"if:"}}'),"invalid_python_syntax")
    def test_extra_key(self): self.check(self.envelope('{"files":{"a.py":"x=2"},"tool":"shell"}'),"invalid_files")
    def test_symlink_parent(self):
        (self.root/"nested"/"b.py").unlink()
        (self.root/"nested").rmdir()
        (self.root/"nested").symlink_to(self.root,target_is_directory=True)
        self.check(self.envelope('{"files":{"nested/b.py":"x=2"}}'),"symlink_component")
    def test_schema_scope(self):
        s=response_schema(self.allowed)
        self.assertFalse(s["properties"]["files"]["additionalProperties"])
        self.assertEqual(set(s["properties"]["files"]["properties"]),set(self.allowed))

class TrafficContracts(unittest.TestCase):
    def evaluate(self,**changes):
        values=dict(weight_bytes=51_741_599_936,active_read_bytes=2_000_000_000,resident_bytes=10_000_000_000,
                    address_limit=13_461_275_648,runtime_bytes=2_147_483_648,disk_free=91_078_430_720,
                    disk_reserve=8*1024**3,target_tps=5,bandwidth_bytes_s=363_020_000,hit_ratio=0.95,mapped_whole=True)
        values.update(changes)
        return feasibility(**values)
    def test_mmap_not_resident(self):
        r=self.evaluate()
        self.assertFalse(r["address_ok"]); self.assertTrue(r["resident_ok"]); self.assertTrue(r["disk_ok"])
    def test_bandwidth(self):
        r=self.evaluate(hit_ratio=0)
        self.assertEqual(r["required_storage_bytes_s"],10_000_000_000)
        self.assertAlmostEqual(r["minimum_required_hit_ratio"],0.963698)
        self.assertFalse(r["target_transfer_feasible"])
    def test_cache_scenario(self):
        r=self.evaluate(hit_ratio=.99,mapped_whole=False)
        self.assertTrue(r["address_ok"]); self.assertTrue(r["target_transfer_feasible"])
        self.assertTrue(r["non_transfer_compute_excluded"])
    def test_invalid(self):
        with self.assertRaises(ValueError): self.evaluate(hit_ratio=1.1)
        with self.assertRaises(ValueError): self.evaluate(bandwidth_bytes_s=0)
    def test_no_miss(self): self.assertIsNone(self.evaluate(hit_ratio=1)["transfer_only_tps"])
