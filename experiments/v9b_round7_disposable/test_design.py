import unittest
from .design import new_tasks,lock_retention,compare,gate,qualification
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

    def test_combined_generator_family_budget(self):
        old=("funding","margin","microstructure","pnl","research","risk","scanner","sizing")
        structured=("add","subtract","multiply","divide","margin","pnl","funding","risk","scanner")
        def rows(families,tag):
            return [dict(id=f"{tag}-{f}-{i}",messages=[dict(content=f"{tag} {f} {i}")],provenance=dict(split="train",family=f,exact_answer="0")) for f in families for i in range(32)]
        pool=qualification(rows(old,"old"),rows(structured,"structured"),set())
        self.assertEqual(len(pool),90)
        self.assertEqual(len({r["family"] for r in pool}),12)
        self.assertEqual(sum(r["family"]=="scanner" for r in pool),24)
        self.assertEqual(len(lock_retention(pool,[True]*len(pool))),12)

    def test_actual_public_generator_qualification(self):
        from vincent.neural_fusion.arithmetic_continuation import curriculum
        from vincent.neural_fusion.structured_arithmetic import make_curriculum
        old, oldval, _ = curriculum()
        structured, structval = make_curriculum()
        known = {r["messages"][0]["content"] for r in oldval + structval}
        known.update(r["prompt"] for r in new_tasks())
        pool = qualification(old, structured, known)
        self.assertEqual(len(pool), 90)
        self.assertEqual(len({r["family"] for r in pool}), 12)
        self.assertFalse(known.intersection(r["prompt"] for r in pool))
        self.assertEqual(pool, qualification(old, structured, known))
        self.assertEqual(len(lock_retention(pool, [True]*len(pool))), 12)
