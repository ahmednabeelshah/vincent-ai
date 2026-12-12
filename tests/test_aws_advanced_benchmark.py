import tempfile,unittest
from pathlib import Path
from vincent.aws_unified.advanced_benchmark import cases,grade,accept_prefix,build_corpus
from vincent.aws_unified.context_index import ContextIndex
class FakeEncoding:
    def encode_ordinary(self,text):return text.split()
class AdvancedTests(unittest.TestCase):
    def test_strict_grading(self):
        expected=cases()[0]["answer"]
        import json
        self.assertTrue(grade(json.dumps(expected),expected)["pass"])
        self.assertFalse(grade(json.dumps({**expected,"net":0}),expected)["pass"])
        self.assertFalse(grade('{"units":1,"units":2}',expected)["pass"])
        self.assertFalse(grade("prose "+json.dumps(expected),expected)["pass"])
    def test_cutoff(self):
        self.assertEqual(accept_prefix("R1=123\nR2=4",["R1=123","R2=456"],"length"),["R1=123"])
        with self.assertRaises(ValueError):accept_prefix("R1=123\nR1=123",["R1=123","R2=456"],"stop")
    def test_corpus(self):
        with tempfile.TemporaryDirectory() as root:
            index=ContextIndex(Path(root)/"test.db")
            try:
                r=build_corpus(index,FakeEncoding(),1000)
                self.assertTrue(r["pass"],r)
                self.assertEqual(len(r["recall"]),4)
            finally:index.db.close()
if __name__=="__main__":unittest.main()
