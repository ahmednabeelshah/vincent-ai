import unittest
from routing import select
from attribution import scan, P, B
from cpu_study import planted
from gates import EXPECTED
from sidecar import Table, IsolatedReadout
from ledger_data import EVENTS, STATES, lessons, delta
from followup_data import counterfactual
from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer

class Controls(unittest.TestCase):
    def test_known_interactions(self):
        study=scan(planted)
        self.assertEqual(len(study["singles"]),83)
        self.assertEqual(study["pairs"],1891)
        for keys in (P,B):
            for i,label in enumerate(("destructive","redundancy","synergy")):
                pair="+".join(keys[2*i:2*i+2])
                self.assertEqual(study["interactions"][pair][0],label+"_candidate")
        self.assertEqual(select(None,study,{}),())
        self.assertEqual(select(dict(EXPECTED),study,{}),())
    def test_assisted_coverage(self):
        table=Table(lessons())
        wrap=IsolatedReadout(None,numeric_answer,table)
        # Check all 48 combinations, including 16 excluded in training, across three amounts.
        for e,w in enumerate(EVENTS):
            for s,m in enumerate(STATES):
                for x in (91,157,601):
                    q=f"Signed ledger v1 opening 200\n{w} {m} {x}\nClosing balance?"
                    self.assertEqual(wrap.apply(q,"?",True,True),("ANSWER: "+str(200+delta(e,s,x)[1]),"assisted"))
                    self.assertEqual(wrap.apply(q,"ANSWER: -25",True,True),("ANSWER: -25","identity"))
                    self.assertEqual(wrap.apply(q,"?",False,True),("?","identity"))
        # The strict wrapper does not get credit for broad-grammar research-mode scores.
        self.assertEqual(sum(table.strict(t) is not None for name in "CD" for pair in counterfactual(name)
                             for t,y in pair),0)
