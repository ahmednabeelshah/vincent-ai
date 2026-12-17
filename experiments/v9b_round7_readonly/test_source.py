import hashlib,io,tempfile,unittest
from pathlib import Path
from .source import fetch_exact,_copy,NoRedirect
class Response(io.BytesIO):
    status=200
class Opener:
    def __init__(self,b):self.b=b;self.urls=[]
    def open(self,req,timeout):
        self.urls.append(req.full_url);return Response(self.b)
class TestReadOnly(unittest.TestCase):
    def test_exact(self):
        b=b"public fixture only"
        spec=dict(schema="fixture",historical_commit="a"*40,files={"data/train":dict(size=len(b),git_blob=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest(),sha256=hashlib.sha256(b).hexdigest())})
        o=Opener(b)
        with tempfile.TemporaryDirectory() as tmp:
            doc=fetch_exact(Path(tmp),spec,lambda:None,o)
            self.assertEqual(doc["files"]["data/train"]["sha256"],hashlib.sha256(b).hexdigest())
            self.assertEqual(len(o.urls),1)
            self.assertTrue(o.urls[0].endswith("/"+"a"*40+"/data/train"))
    def test_wrong_bytes(self):
        b=b"abcd";spec=dict(schema="fixture",historical_commit="a"*40,files={"train":dict(size=4,git_blob="a"*40,sha256="b"*64)})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):fetch_exact(Path(tmp),spec,lambda:None,Opener(b))
    def test_short_or_extra(self):
        for b in (b"x",b"xxxxx"):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):_copy(Response(b),Path(tmp)/"one",4,lambda:None)
    def test_redirect(self):
        with self.assertRaises(ValueError):NoRedirect().redirect_request()
