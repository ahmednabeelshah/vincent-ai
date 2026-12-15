import sys
import unittest
import urllib.error
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import termux_devagent as d
from test_termux_agent_controller import ANS, answer

KEYS = {"GEMINI_API_KEY":"fixture", "GROQ_API_KEY":"fixture", "OPENROUTER_API_KEY":"fixture"}
class FusionTests(unittest.TestCase):
    def test_independent_proposals_and_refinement(self):
        seen=[]
        def call(route,keys,prompt):
            seen.append((route,prompt))
            return answer(route,keys,prompt)
        s=d.run(d.fresh(), KEYS, lambda s:None, call=call, emit=lambda s:None)
        self.assertEqual(s["status"],"validated")
        self.assertEqual(len(seen),12)
        for stage in s["stages"].values():
            self.assertEqual(stage["classification"],"collaborative")
            self.assertTrue(stage["refinement_verified"])
            self.assertEqual(stage["independent_providers"],2)
        self.assertEqual(sum(x["winner"]["tests"] for x in s["stages"].values()),41024)
        self.assertEqual(sum("Review these two" in p for _,p in seen),4)
        d.run(s,KEYS,lambda s:None,call=lambda *a:self.fail("repeated finished stage"),emit=lambda s:None)
    def test_invalid_refinement_cannot_win(self):
        def call(route,keys,prompt):
            if "Review these two" in prompt: return "__import__('os')"
            return answer(route,keys,prompt)
        s=d.run(d.fresh(),KEYS,lambda s:None,call=call,emit=lambda s:None)
        self.assertEqual(s["status"],"validated")
        self.assertFalse(any(x["refinement_verified"] for x in s["stages"].values()))
    def test_quota_failure_and_single_provider_label(self):
        def call(route,keys,prompt):
            if route=="groq": raise urllib.error.HTTPError("https://example.invalid",429,"quota",{"Retry-After":"7200"},None)
            return answer(route,keys,prompt)
        s=d.run(d.fresh(),{"GROQ_API_KEY":"fixture"},lambda s:None,call=call,clock=lambda:100,emit=lambda s:None)
        self.assertEqual(s["status"],"validated")
        self.assertEqual(s["cooldowns"]["groq"],7300)
        self.assertTrue(all(x["classification"]=="single_provider_fallback" for x in s["stages"].values()))
    def test_pause_and_resume(self):
        def fail(*a): raise RuntimeError("offline")
        s=d.run(d.fresh(),{},lambda s:None,call=fail,clock=lambda:100,emit=lambda s:None)
        self.assertEqual(s["status"],"paused_no_valid_candidate")
        s=d.run(s,{},lambda s:None,call=answer,clock=lambda:1000,emit=lambda s:None)
        self.assertEqual(s["status"],"validated")
    def test_invalid_candidate_rejected(self):
        self.assertIsNone(d.select(d.core.TASKS[0],[{"route":"kilo","phase":"independent","expression":"0"}]))
if __name__=="__main__": unittest.main()
