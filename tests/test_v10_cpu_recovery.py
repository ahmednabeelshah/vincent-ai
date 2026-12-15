import importlib.util, pathlib, unittest
p=pathlib.Path(__file__).resolve().parents[1]/"vincent/neural_fusion/v10_cpu_recovery.py"
spec=importlib.util.spec_from_file_location("helper",p); h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
class Store:
    def __init__(self,root,identity,allow_snapshots=False): self.data={}
    def get_json(self,n): return self.data.get(n)
    def put_json(self,n,v): self.data[n]=v
class Tests(unittest.TestCase):
    def test_gpu_cache_never_writes_or_regenerates(self):
        original=Store(None,None);original.put_json("fresh-v10-0000",[1])
        o=h.overlay_class(Store)(None,None,original=original)
        self.assertEqual(o.get_json("fresh-v10-0000"),[1])
        with self.assertRaises(ValueError):o.get_json("fixed-0000")
        with self.assertRaises(RuntimeError):o.put_json("fresh-v10-0000",[2])
        o.put_json("ablate-blocks-0000",[3]);self.assertEqual(o.get_json("ablate-blocks-0000"),[3]);self.assertIsNone(original.get_json("ablate-blocks-0000"))
    def test_exact_parity_not_score_only(self):
        a=[{"generated_ids":[1],"generated_text":"1"}]
        self.assertEqual(h.require_token_parity(a,a),1)
        with self.assertRaises(ValueError):h.require_token_parity(a,[{"generated_ids":[2],"generated_text":"1"}])
    def test_notebook_cpu_only(self):
        s=(p.parents[2]/"notebooks/56_vincent_v10_cpu_resume.py").read_text()
        compile(s,"cpu","exec");self.assertNotIn("torch.cuda",s);self.assertNotIn("train_v10_joint(",s)
        self.assertIn('evaluation-cpu-v1',s);self.assertIn('require_token_parity(expected,actual)',s)
