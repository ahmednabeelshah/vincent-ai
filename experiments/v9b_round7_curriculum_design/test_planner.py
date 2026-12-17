import unittest
from hashlib import sha256
from dataclasses import replace
from .planner import Pair,plan,VARIANTS
def fixture(width=200):
    out=[]
    for f,vs in VARIANTS.items():
        for v in vs:
            for i in range(4 if f=="margin" else 2):
                h=lambda x:sha256(f"{v}:{i}:{x}".encode()).hexdigest()
                out.append(Pair(h("id"),h("prompt"),f,v,width,max(1,width-20)))
    return out
class Planner(unittest.TestCase):
    def test_all_variants_and_disjoint(self):
        r,s=plan(fixture(),width_budget=8192)
        self.assertEqual(r["status"],"PLAN_ONLY")
        self.assertEqual({a.variant for a,b in s},{v for vs in VARIANTS.values() for v in vs})
        self.assertEqual(len(s),8)
        self.assertEqual(len({p.identity for row in s for p in row}),16)
        self.assertEqual(r["full_width_sum"]-r["compact_width_sum"],160)
        self.assertEqual(r["width"],256)
        self.assertEqual([a.family for a,b in s],list(VARIANTS)*2)
    def test_order_invariance(self):
        self.assertEqual(plan(fixture(),width_budget=8192),plan(reversed(fixture()),width_budget=8192))
    def test_no_relaxation(self):
        self.assertEqual(plan(fixture()[:-1],width_budget=8192)[0]["status"],"HOLD_VARIANT_CAPACITY")
        self.assertEqual(plan(fixture(),width_budget=200)[0]["status"],"HOLD_WIDTH_BUDGET")
    def test_widen_without_truncation(self):
        r,s=plan(fixture(400),width_budget=8192)
        self.assertEqual(r["width"],512)
        self.assertTrue(all(a.full_width==400 for a,b in s))
    def test_duplicate_and_invalid(self):
        rows=fixture()
        for bad in (rows+[rows[0]],rows+[replace(rows[0],identity="f"*64)],
                    [replace(rows[0],variant="unknown")]+rows[1:],
                    [replace(rows[0],full_width=513)]+rows[1:]):
            with self.assertRaises(ValueError):plan(bad,width_budget=8192)
if __name__=="__main__":unittest.main()
