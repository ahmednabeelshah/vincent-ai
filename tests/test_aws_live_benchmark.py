import json,tempfile,unittest,re
from pathlib import Path
from vincent.aws_unified.live_benchmark import run_suite,corpus,score
class BenchmarkTests(unittest.TestCase):
    def test_score(self):
        self.assertTrue(score("100000 200000 300000",[100000,200000])["pass"])
        self.assertFalse(score("100000 200000 300001",[100000,200000])["pass"])
    def test_suite_mock(self):
        _,_,values=corpus()
        count=[]
        def transport(model,messages,out):
            count.append(model)
            if len(count)==4:text=" ".join(map(str,values[:2]))
            elif len(count)==5:text=" ".join(map(str,values[:2]+[sum(values[:2])]))
            else:text=" ".join(map(str,values+[sum(values)]))
            return {"choices":[{"message":{"content":text},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":30}}
        with tempfile.TemporaryDirectory() as root:
            r=run_suite(Path(root)/"run",transport)
            self.assertEqual(r["status"],"PASS",r)
            self.assertFalse(r["provider_live"])
            self.assertEqual(len(count),6)
            self.assertLess(r["estimated_total_usd"],0.25)
            self.assertTrue((Path(root)/"run"/"vincent_live_context_report.json").is_file())
if __name__=="__main__":unittest.main()
