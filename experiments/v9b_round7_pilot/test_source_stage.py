import hashlib,tempfile,unittest,json
from pathlib import Path
from .source_stage import stage,verify_staged,inspect,MARKER,SPEC
class TestStage(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.src=self.root/"input";self.src.mkdir()
        self.dst=self.root/"private"
        b=b"public synthetic fixture"
        (self.src/"train").write_bytes(b)
        self.spec=dict(schema="fixture",historical_commit="test",files={"train":dict(size=len(b),git_blob=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest(),sha256=hashlib.sha256(b).hexdigest())})
    def test_inventory(self):
        self.assertEqual(len(SPEC["files"]),6)
        self.assertEqual(sum(v["size"] for v in SPEC["files"].values()),10476580)
    def test_stage_readback_no_overwrite(self):
        doc=stage(self.src,self.dst,self.spec)
        self.assertEqual(doc,verify_staged(self.dst,self.spec))
        self.assertEqual((self.src/"train").read_bytes(),(self.dst/"train").read_bytes())
        with self.assertRaises(ValueError):stage(self.src,self.dst,self.spec)
    def test_corruption(self):
        stage(self.src,self.dst,self.spec)
        p=self.dst/"train";p.write_bytes(b"x"*p.stat().st_size)
        with self.assertRaises(ValueError):verify_staged(self.dst,self.spec)
    def test_no_marker(self):
        stage(self.src,self.dst,self.spec);(self.dst/MARKER).unlink()
        with self.assertRaises(ValueError):verify_staged(self.dst,self.spec)
    def test_symlink(self):
        p=self.src/"train";p.rename(self.src/"other");p.symlink_to(self.src/"other")
        with self.assertRaises(ValueError):stage(self.src,self.dst,self.spec)
        self.assertFalse(self.dst.exists())
    def test_wrong_source(self):
        p=self.src/"train";p.write_bytes(b"x"*p.stat().st_size)
        with self.assertRaises(ValueError):stage(self.src,self.dst,self.spec)
        self.assertFalse(self.dst.exists())
