import unittest
from .design import new_tasks,lock_retention,compare,gate
class Contract(unittest.TestCase):
    def test_panels(self):
        p=new_tasks()
        self.assertEqual(len(p),24)
        self.assertEqual([r["panel"] for r in p],["transfer"]*12+["composition"]*12)
        self.assertEqual(len(set(r["prompt"] for r in p)),24)
        self.assertEqual({r["family"] for r in p},{"funding","margin","pnl","sizing"})
    def test_qualification(self):
        p=[dict(family=str(i%2),id=str(i)) for i in range(16)]
        self.assertEqual(len(lock_retention(p,[True]*16)),12)
        self.assertEqual(lock_retention(p,[True]*11+[False]*5),[])
        self.assertEqual(lock_retention([dict(family="one")]*16,[True]*16),[])
    def test_strict_gate(self):
        a=[True]*12+[False]*12+[True]*12
        b=[True]*12+[True]+[False]*11+[True]*12
        x=compare(a,b)
        self.assertTrue(gate(x,x))
        self.assertFalse(gate(compare(a,a),x))
        b[0]=False
        self.assertFalse(gate(compare(a,b),x))
        b[0]=True;b[-1]=False
        self.assertFalse(gate(compare(a,b),x))
