import unittest, json
from replicate import replication, HERE, Table, IsolatedReadout, inputs
from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer

class Replication(unittest.TestCase):
    def test_scores(self):
        result=replication()
        self.assertEqual(result,json.loads((HERE/"results/replicate.json").read_text()))
        self.assertFalse(result["matched"])
    def test_identity(self):
        read=IsolatedReadout(None,numeric_answer,Table(inputs()[0]))
        q="Signed ledger v1 opening 112\nfee opposite 8\ndeposit canceled 22\nClosing balance?"
        self.assertEqual(read.apply(q,"bad",True,True),("ANSWER: 120","assisted"))
        self.assertEqual(read.apply(q,"bad",False,True),("bad","identity"))
        self.assertEqual(read.apply(q,"bad",True,False),("bad","identity"))
        self.assertEqual(read.apply(q,"ANSWER: 7",True,True),("ANSWER: 7","identity"))
        self.assertEqual(read.apply(q,"-10.75",True,False),("ANSWER: -10.75","format"))
        self.assertEqual(read.apply(q,"1 and 2",True,False),("1 and 2","identity"))
