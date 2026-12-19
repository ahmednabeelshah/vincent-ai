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


class TestIndependentDeny(unittest.TestCase):
    def test_deny_propagates_across_connected_aliases(self):
        from experiments.v9b_round7_learning.semantic import quarantine
        keep,counts=quarantine([{"a"},{"a","b"},{"b","c"},{"z"}],["1","1","1","2"],{"c"})
        self.assertEqual(keep,[3])
        self.assertEqual(counts.get("blocked"),3)
        self.assertEqual(len(keep)+sum(counts.values()),4)
    def test_quarantine_categories_exclusive(self):
        from experiments.v9b_round7_learning.semantic import quarantine
        keep,counts=quarantine([{"a"},{"a"},{"b"},{"b"},{"c"},{"c"},{"z"}],["1","2","3","3","4","5","6"],{"a"})
        self.assertEqual(keep,[2,6])
        self.assertEqual(counts,{"blocked":2,"duplicate":1,"conflict":2})
        self.assertEqual(len(keep)+sum(counts.values()),7)
    def test_independent_deny_wired_before_grouping(self):
        # Source-only integration contract: no private data or model imports.
        import ast
        root=Path(__file__).resolve().parents[2]
        audit=ast.parse((root/"experiments/v9b_round7_complete/audit.py").read_text())
        fn=next(n for n in audit.body if isinstance(n,ast.FunctionDef) and n.name=="audit")
        init=next(n for n in ast.walk(fn) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="deny" for t in n.targets))
        call=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="quarantine")
        self.assertLess(init.lineno,call.lineno)
        self.assertIn("independent_deny",ast.unparse(init.value))
        self.assertEqual(ast.unparse(call.args[2]),"deny")
        data=ast.parse((root/"experiments/v9b_round7_pilot/data.py").read_text())
        calls=[n for n in ast.walk(data) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="audit"]
        self.assertEqual(len(calls),1)
        self.assertTrue(any(k.arg=="independent_deny" and ast.unparse(k.value)=="deny" for k in calls[0].keywords))

class TestAdmissionProbe(unittest.TestCase):
    def test_source_only_probe_boundary(self):
        import ast
        root=Path(__file__).resolve().parents[2]
        source=(root/"notebooks/research/cpu_r7_admission_probe.py").read_text()
        ast.parse(source)
        self.assertIn('open_grant(dbutils,root/"notebooks/research/cpu_r7_actual_curriculum_pilot.py","pilot")',source)
        self.assertIn('private_file(g["deny_path"],g["deny_sha256"])',source)
        self.assertIn('private_file(g["panel_path"],g["panel_file_sha256"])',source)
        self.assertIn("bound_source(g,lease)",source)
        for forbidden in ("restore_expanded_checkpoint(", ".backward(", ".step(", ".save(", ".write_text(", "print(", "str(exc)", "read_text("):
            self.assertNotIn(forbidden,source)
