import hashlib
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from bridge import checkpoint_custody as c

class Store:
    def __init__(self):
        self.data={}
        self.writes=[]
        self.fail=None
    def mkdir(self,i): pass
    def exists(self,i,n): return (i,n) in self.data
    def read(self,i,n): return io.BytesIO(self.data[i,n])
    def write(self,i,n,f):
        if n==self.fail: raise OSError("interruption")
        if (i,n) in self.data: raise FileExistsError()
        self.data[i,n]=f.read()
        self.writes.append(n)

class Custody(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.src=self.root/"source"
        self.src.mkdir()
        self.part=self.src/"part-0000.safetensors"
        self.part.write_bytes(b"synthetic bytes only")
        f=c.file_spec(self.part)
        m=self.src/"manifest.json"
        m.write_bytes(c.encoded(dict(step=2,files={f["name"]:[f["size"],f["sha256"]]})))
        (self.src/"COMPLETE").write_text(c.file_spec(m)["sha256"])
        self.doc=c.journal_manifest(self.src,"a"*40)
        self.id=c.validate(self.doc)
        self.store=Store()
    def test_publish_and_restore(self):
        self.assertEqual(c.publish(self.store,self.src,self.doc),self.id)
        self.assertEqual(self.store.writes[-1],c.MARKER)
        self.assertEqual(c.verify(self.store,self.id),self.doc)
        out=self.root/"out"
        c.restore(self.store,self.id,out)
        self.assertEqual((out/self.part.name).read_bytes(),self.part.read_bytes())
        self.assertEqual(c.restore(self.store,self.id,out),self.doc)
        self.assertEqual(set(x.name for x in out.iterdir()),{x["name"] for x in self.doc["files"]})
        self.assertEqual(c.journal_manifest(out,self.doc["source"]),self.doc)
        before=list(self.store.writes)
        c.publish(self.store,self.src,self.doc)
        self.assertEqual(self.store.writes,before)
    def test_resume_after_interruption(self):
        self.store.fail="manifest.json"
        with self.assertRaises(OSError): c.publish(self.store,self.src,self.doc)
        self.assertFalse(self.store.exists(self.id,c.MARKER))
        self.store.fail=None
        c.publish(self.store,self.src,self.doc)
        self.assertEqual(self.store.writes.count(self.part.name),1)
    def test_corrupt_remote_denied(self):
        c.publish(self.store,self.src,self.doc)
        self.store.data[self.id,self.part.name]=b"corrupt"
        with self.assertRaises(ValueError): c.verify(self.store,self.id)
        with self.assertRaises(ValueError): c.restore(self.store,self.id,self.root/"out")
        self.assertFalse((self.root/"out"/c.MARKER).exists())
    def test_corrupt_local_denied_before_write(self):
        self.part.write_bytes(b"corrupt")
        with self.assertRaises(ValueError): c.publish(self.store,self.src,self.doc)
        self.assertFalse(self.store.writes)
    def test_traversal_and_legacy_pin(self):
        bad=dict(self.doc,files=[dict(self.doc["files"][0],name="../bad")])
        with self.assertRaises(ValueError): c.validate(bad)
        doc=c.retention_manifest()
        self.assertEqual(sum(x["size"] for x in doc["files"]),883479210)
        with self.assertRaises(ValueError): c.validate(dict(doc,assembled_sha256="0"*64))
    def test_public_denied(self):
        with patch.dict("os.environ",{"GITHUB_ACTIONS":"true"}):
            with self.assertRaises(ValueError): c.VolumeStore()
            with self.assertRaises(ValueError): c.SDKStore("fixture","missing")

if __name__=="__main__":
    unittest.main()
