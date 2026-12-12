import tempfile,unittest
from pathlib import Path
from vincent.aws_unified.engine import REGISTRY,Store,Engine,Blocked,Rejected,Uncertain,candidates

def cfg():
    return {"budget_usd":1,"total_token_budget":500000,"models":{m:{"input_usd_per_million":1,"output_usd_per_million":1} for m in REGISTRY}}

def ok(text="output",finish="stop"):
    return {"choices":[{"message":{"content":text},"finish_reason":finish}],"usage":{"prompt_tokens":100,"completion_tokens":10}}

class TestEngine(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/"db.sqlite"
        self.s=Store(self.path)
    def tearDown(self):
        self.s.db.close();self.tmp.cleanup()
    def test_registry(self):
        self.assertEqual(len(REGISTRY),34)
        self.assertNotIn("anthropic.claude-sonnet-5",REGISTRY)
    def test_skills(self):
        self.assertEqual(candidates("code",[{"role":"user","content":"hello"}],128,cfg())[0]["id"],"qwen.qwen3-coder-next")
        self.assertEqual(candidates("read",[{"role":"user","content":"hello"}],128,cfg())[0]["id"],"openai.gpt-oss-20b")
    def test_rejection_fallback(self):
        calls=[]
        def transport(m,*args):
            calls.append(m)
            if len(calls)==1:raise Rejected("throttled")
            return ok()
        e=Engine(self.s,cfg(),transport)
        self.assertEqual(e.generate("code",[{"role":"user","content":"x"}])["model"],calls[1])
        self.assertEqual(len(calls),2)
    def test_resume_and_length_handoff(self):
        calls=[]
        def transport(m,messages,out):
            calls.append((m,messages))
            return ok("PREFIX" if len(calls)==1 else "SUFFIX","length" if len(calls)==1 else "stop")
        e=Engine(self.s,cfg(),transport)
        ident=e.create("Write report",[{"role":"write","instruction":"Draft"}])
        self.assertEqual(e.run(ident,1)["status"],"ready")
        self.s.db.close();self.s=Store(self.path)
        t=Engine(self.s,cfg(),transport).run(ident,1)
        self.assertEqual(t["status"],"complete")
        self.assertNotEqual(calls[0][0],calls[1][0])
        self.assertIn("PREFIX",calls[1][1][1]["content"])
        self.assertEqual([s["text"] for s in t["segments"]],["PREFIX","SUFFIX"])
    def test_uncertain_no_retry(self):
        calls=[]
        def transport(*a):calls.append(a);raise Uncertain("timeout")
        e=Engine(self.s,cfg(),transport)
        ident=e.create("Goal",[{"role":"read","instruction":"Read"}])
        with self.assertRaises(Uncertain):e.run(ident)
        with self.assertRaises(Blocked):e.run(ident)
        self.assertEqual(len(calls),1)
        self.assertEqual(len(self.s.usage()),1)
    def test_budget(self):
        c=cfg();c["total_token_budget"]=1
        with self.assertRaises(Blocked):Engine(self.s,c,lambda *a:self.fail("network")).generate("read",[{"role":"user","content":"x"}])
    def test_unknown_price_denied(self):
        c=cfg();c["models"]["zai.glm-5"]["input_usd_per_million"]=None
        with self.assertRaises(Blocked):Engine(self.s,c)
    def test_oversized_context_refused(self):
        with self.assertRaises(Blocked):Engine(self.s,cfg(),lambda *a:self.fail("network")).generate("read",[{"role":"user","content":"x"*100000}])
    def test_quota_rotation(self):
        c=cfg();c["models"]["openai.gpt-oss-20b"]["input_tpm"]=1
        r=Engine(self.s,c,lambda *a:ok()).generate("read",[{"role":"user","content":"x"}])
        self.assertNotEqual(r["model"],"openai.gpt-oss-20b")
if __name__=="__main__":unittest.main()
