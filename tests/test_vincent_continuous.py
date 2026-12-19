import unittest
from scripts import vincent_continuous as m

def initial():
    return dict(schema=2,total=0,batch=[],arms={},last_run=None,last_batch=None,route={},actual=[])

def result(arm=None,eligible=True):
    return dict(arm=arm or m.ARMS[0],status="COMPLETE",dev_gain=.15,test_gain=.13,eligible=eligible)

class Continuous(unittest.TestCase):
    def test_split_pairs(self):
        a,b,c=[m.pairs(4,s) for s in ("train","dev","test")]
        self.assertEqual(len(a),48)
        self.assertFalse(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
        self.assertEqual(a,m.pairs(4,"train"))
    def test_public_actual_training(self):
        row=m.experiment(14,"scaled-pair")
        self.assertEqual(row["status"],"COMPLETE")
        self.assertEqual(row["test"]["tested"],96)
        self.assertEqual(row["test"]["pairs"],48)
        self.assertLessEqual(row["test"]["both"],48)
        self.assertEqual(row["test"]["both"]*2+row["test"]["same"],row["test"]["correct"])
        self.assertLess(row["seconds"],30)
    def test_duplicate_and_failure(self):
        o=initial();m.record(o,result(),"1")
        self.assertFalse(m.record(o,result(),"1"))
        m.record(o,dict(arm=m.ARMS[1],status="FAILED",eligible=False),"2")
        self.assertEqual(o["total"],2)
        self.assertEqual(o["arms"][m.ARMS[1]]["failures"],1)
    def test_admission_not_submission(self):
        o=initial()
        for i in range(8):m.record(o,result(),str(i+1))
        self.assertEqual(o["route"]["state"],"PRIVATE_REVIEW_REQUIRED")
        self.assertFalse(o["route"]["private_submitted"])
        self.assertEqual(o["route"]["max_cpu_runs_per_day"],3)
    def test_archive_50(self):
        o=initial()
        for i in range(50):m.record(o,result(eligible=False),str(i+1))
        self.assertEqual(m.archive_body(o),m.archive_body(o))
        self.assertIn('"sequence":50',m.archive_body(o))
        self.assertEqual(o["route"]["state"],"STAGNATION_REVIEW")
        with self.assertRaises(ValueError):m.record(o,result(),"51")
    def test_explore_then_adapt(self):
        o=initial()
        for i in range(15):m.record(o,result(m.choose(o["arms"],o["total"])),str(i+1))
        self.assertEqual(set(o["arms"]),set(m.ARMS))
        self.assertTrue(all(s["n"]==3 for s in o["arms"].values()))
    def test_schema_fail_closed(self):
        o=initial();o["total"]=1
        with self.assertRaises(ValueError):m.validate(o)

if __name__=="__main__":unittest.main()
