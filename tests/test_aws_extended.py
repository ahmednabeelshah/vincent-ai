import tempfile,unittest
from pathlib import Path
from vincent.aws_unified.extended import Extended
from vincent.aws_unified.engine import REGISTRY,Blocked,Uncertain,estimate
def config():
    return {"budget_usd":10,"total_token_budget":10000000,"models":{m:{"input_usd_per_million":1,"output_usd_per_million":1} for m in REGISTRY}}
def response(text="needle evidence",finish="stop"):
    return {"choices":[{"message":{"content":text},"finish_reason":finish}],"usage":{"prompt_tokens":100,"completion_tokens":10}}
class ExtendedTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=Path(self.tmp.name)/"db.sqlite";self.calls=[]
        def transport(m,msg,out):
            self.calls.append((m,msg))
            self.assertLessEqual(estimate(msg)+out,REGISTRY[m]["working_context"])
            return response()
        self.transport=transport
        self.e=Extended(self.path,config(),transport)
    def tearDown(self):
        self.e.db.close();self.e.index.db.close();self.tmp.cleanup()
    def test_fusion_resume(self):
        self.e.index.ingest("a","source","needle exact facts")
        t=self.e.create("a","needle","fusion")
        self.assertEqual(self.e.run(t,2)["status"],"ready")
        self.e.db.close();self.e.index.db.close();self.e=Extended(self.path,config(),self.transport)
        self.assertEqual(self.e.run(t,1)["status"],"complete")
        self.assertEqual(len({m for m,_ in self.calls}),3)
        self.assertIn("needle exact facts",self.calls[-1][1][1]["content"])
        self.assertIn("needle evidence",self.calls[-1][1][1]["content"])
    def test_scan(self):
        self.e.index.ingest("a","source","word "*1600)
        t=self.e.create("a","identify facts","scan")
        for _ in range(10):
            w=self.e.run(t,4)
            if w["status"]=="complete":break
        self.assertEqual(w["status"],"complete")
        self.assertEqual(w["mapped"],6)
        self.assertGreater(w["calls"],w["mapped"])
    def test_uncertain_not_retried(self):
        self.e.index.ingest("a","source","needle")
        t=self.e.create("a","needle")
        self.e.engine.transport=lambda *a:response(finish="length")
        with self.assertRaises(Uncertain):self.e.run(t)
        self.assertEqual(self.e.show(t)["status"],"uncertain")
        with self.assertRaises(Blocked):self.e.run(t)
if __name__=="__main__":unittest.main()
