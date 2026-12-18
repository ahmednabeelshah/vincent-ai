"""Focused public fixture tests for streaming and pre-admitted restore."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from bridge import checkpoint_cas_v2 as c
from bridge.test_checkpoint_cas_v2 import ARGS, budget


class ShortRead(BytesIO):
    def read(self,n=-1):
        return super().read(min(n,3) if n>=0 else 3)


class TransportProof(unittest.TestCase):
    def test_short_reads_and_corruption(self):
        data=b"example data"
        class Store:
            def size(self,*_):return len(data)
            def read(self,*_):return ShortRead(data)
        self.assertEqual(c.read_exact(Store(),"chunks",c.digest(data),len(data),budget()),data)
        with self.assertRaises(c.Integrity):
            c.read_exact(Store(),"chunks","a"*64,len(data),budget())

    def test_publish_reserves_restore_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            store=c.PosixStore(p/"store")
            folder=p/f"g-{1:012d}-{'a'*32}";folder.mkdir()
            data=b"synthetic"
            (folder/"part-0000.safetensors").write_bytes(data)
            native=c.canonical(dict(identity=ARGS["binding"],step=1,
                files={"part-0000.safetensors":[len(data),c.digest(data)]}))
            (folder/"manifest.json").write_bytes(native);(folder/"COMPLETE").write_text(c.digest(native))
            probe,_=c.scan(folder,previous=None,budget=budget(),**ARGS)
            total=sum(c.validate(probe).values());raw=c.canonical(probe)
            publish_transfer=2*(total+len(raw))
            with self.assertRaises(c.Capacity):
                c.publish_and_restore(store,folder,p/"restore",previous=None,layout="file",
                    budget=budget(transfer=publish_transfer),**ARGS)
            self.assertEqual(list((store.root/"chunks").iterdir()),[])
            ident,target,receipt=c.publish_and_restore(store,folder,p/"restore",previous=None,
                layout="file",budget=budget(),**ARGS)
            self.assertEqual((target/"part-0000.safetensors").read_bytes(),data)
            self.assertTrue(receipt["byte_exact_verified"])
            self.assertFalse(receipt["native_continuation_verified"])
            # A different internally hashed transport manifest can still be
            # inconsistent with the native manifest. It must not restore.
            doc=c.load(store,ident,budget())
            spec=doc["files"]["part-0000.safetensors"]
            bad=b"different bytes";key=c.digest(bad)
            store.put("chunks",key,bad)
            spec.update(size=len(bad),sha256=key,chunks=[key])
            raw=c.canonical(doc);badid=c.digest(raw);store.put("commits",badid,raw)
            with self.assertRaises(c.Integrity):
                c.restore(store,badid,p/"corrupt",budget=budget(),**ARGS)


if __name__=="__main__":
    unittest.main()
