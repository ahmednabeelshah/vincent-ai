import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vincent.lab.discovery import compare, fit, matrix, predict
from vincent.lab.engine import Ledger, train, unpack, export
from vincent.lab.tasks import build
from vincent.factory.contracts import stable_digest


class Loop(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"lab.sqlite"
        self.tasks = {"hidden":[build("inventory",s) for s in ("train","dev")]}

    def test_real_resume_and_replay(self):
        _,partial = train(self.path,self.tasks,9027,limit=2)
        self.assertFalse(partial["frozen"])
        done = train(self.path,self.tasks,9027)
        self.assertEqual(done,train(self.path,self.tasks,9027))
        other = train(self.path.with_name("other.sqlite"),self.tasks,9027)
        self.assertEqual(stable_digest(done),stable_digest(other))
        self.assertTrue(export(done[1])["experiments"])
        with self.assertRaises(ValueError):
            train(self.path,self.tasks,9028)

    def test_interrupt(self):
        train(self.path,self.tasks,23,limit=1)
        db = Ledger(self.path)
        before = db.load()
        with patch("vincent.lab.engine.step",side_effect=InterruptedError()):
            with self.assertRaises(InterruptedError):
                train(self.path,self.tasks,23)
        self.assertEqual(db.load(),before)
        db.close()

    def test_tamper(self):
        train(self.path,self.tasks,15,limit=1)
        db = Ledger(self.path)
        db.db.execute("UPDATE events SET body='{}'")
        with self.assertRaises(ValueError):
            db.load()
        db.close()

    def test_contamination(self):
        tasks = copy.deepcopy(self.tasks)
        tasks["hidden"][1][0] = tasks["hidden"][0][0]
        with self.assertRaises(ValueError):
            train(self.path,tasks,4)

    def test_refuse_bad_numbers(self):
        for x in (float("nan"),float("inf"),True,10**7):
            with self.assertRaises(ValueError):
                matrix([[x]])

    def test_loss_cannot_override_retention(self):
        x = matrix([[0],[1]])
        old = dict(width=1,families=[],weights={})
        new = dict(width=1,families=[],weights={"1":1,"x0":99})
        self.assertFalse(compare(old,new,x,x[:,0]*100)["accepted"])

    def test_unseen_mapping(self):
        x,y = unpack([([i,j],2*i*j-j+3) for i in range(-4,5) for j in range(-4,5)])
        m = fit(x,y,["product"])
        self.assertEqual(float(predict(m,matrix([[17,-13]]))[0]),-426)

    def test_no_untrusted_expression(self):
        with self.assertRaises(ValueError):
            predict(dict(width=1,families=[],weights={"eval(x)":1}),matrix([[1]]))
