import sys, unittest, urllib.error
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import termux_agent_controller as c

ANS={
"remaining":"0 if min(limit, used) < 0 else max(0, limit-used)",
"admissible":"limit>=0 and used>=0 and requested>=0 and now>=0 and until>=0 and used+requested<=limit and now>=until",
"cooldown":"0 if min(failures,retry_after,base,cap)<0 else min(cap,max(retry_after,base*2**min(failures,8)))",
"priority":"-1000000 if min(quality,latency,failures,remaining)<0 or remaining==0 else 10*quality-latency-100*failures",
}
def answer(route,keys,prompt):
    return next(v for k,v in ANS.items() if "for "+k+"(" in prompt)
class RouterTest(unittest.TestCase):
    def test_all_stages_and_source(self):
        s=c.run_tasks(c.fresh(),{"GEMINI_API_KEY":"fixture","GROQ_API_KEY":"fixture"},lambda s:None,call=answer,emit=lambda x:None)
        self.assertEqual(s["status"],"validated")
        self.assertEqual(sum(v["tests"] for v in s["completed"].values()),41024)
        compile(c.module_text(s),"generated.py","exec")
    def test_quota_failover_and_resume(self):
        attempts=[]
        def fail(route,keys,prompt):
            attempts.append(route)
            if route=="gemini": raise urllib.error.HTTPError("https://example.invalid",429,"quota",{"Retry-After":"7200"},None)
            return answer(route,keys,prompt)
        s=c.run_tasks(c.fresh(),{"GEMINI_API_KEY":"fixture"},lambda s:None,call=fail,clock=lambda:100,emit=lambda x:None)
        self.assertEqual(s["status"],"validated")
        self.assertEqual(attempts.count("gemini"),1)
        self.assertEqual(s["cooldowns"]["gemini"],7300)
        self.assertNotEqual(s["completed"]["remaining"]["route"],"gemini")
        c.run_tasks(s,{},lambda s:None,call=lambda *a:self.fail("repeated completed task"),emit=lambda x:None)
    def test_all_fail_pause(self):
        def fail(*a): raise RuntimeError("offline")
        s=c.run_tasks(c.fresh(),{},lambda s:None,call=fail,enabled_oc=False,clock=lambda:100,emit=lambda x:None)
        self.assertEqual(s["status"],"paused_no_eligible_route")
        self.assertEqual(len(s["completed"]),0)
        c.run_tasks(s,{},lambda s:None,call=lambda *a:self.fail("cooldown ignored"),enabled_oc=False,clock=lambda:101,emit=lambda x:None)
        self.assertEqual(len(s["attempts"]),1)
        c.run_tasks(s,{},lambda s:None,call=answer,enabled_oc=False,clock=lambda:1000,emit=lambda x:None)
        self.assertEqual(s["status"],"validated")
    def test_reject_hostile_and_wrong_expression(self):
        for expr in ("__import__('os')","0","limit.__class__","2**100"):
            with self.assertRaises((ValueError,SyntaxError)): c.validate(c.TASKS[0],expr)
    def test_cli_events_and_allowlist(self):
        raw='{"type":"text","part":{"type":"text","text":"{\\"expression\\":\\"limit-used\\"}"}}'
        self.assertEqual(c.oc_text(raw),"limit-used")
        self.assertIn("opencode/deepseek-v4.1-flash-free",c.oc_command(c.OC[0],"fixture"))
        with self.assertRaises(ValueError): c.oc_command("claude-paid","fixture")
    def test_role_routing(self):
        self.assertEqual(c.ORDER["reasoning"][0],"gemini")
        self.assertEqual(c.ORDER["coding"][0],"oc:"+c.OC[0])
        self.assertEqual(c.ORDER["review"][0],"groq")
if __name__=="__main__":unittest.main()
