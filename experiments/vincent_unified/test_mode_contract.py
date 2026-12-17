import unittest
from experiments.vincent_unified.mode_contract import Tensor,scope,adam_step,snapshot,restore
class Modes(unittest.TestCase):
    def setUp(self):
        self.inv=[Tensor("a",1,True),Tensor("b",1,False),Tensor("c",1,False)]
        self.state={t.name:(.25,0.,0.,0) for t in self.inv}
    def test_scopes(self):
        self.assertEqual(scope(self.inv,"fast"),("a",))
        self.assertEqual(scope(self.inv,"full"),("a","b","c"))
        self.assertEqual(scope(self.inv,"adaptive",["b"]),("b",))
    def test_fast_to_full_and_back_checkpoint(self):
        s=self.state
        for mode in ["fast","full","adaptive","fast","full"]:
            active=scope(self.inv,mode,["b"])
            g={k:.02 for k in active}
            nxt=adam_step(s,g,active)
            for k in set(s)-set(active):self.assertEqual(nxt[k],s[k])
            raw,sha=snapshot(nxt)
            self.assertEqual(restore(raw,sha),nxt)
            s=nxt
        self.assertEqual([s[k][3] for k in ("a","b","c")],[4,3,2])
        self.assertEqual(self.state["a"],(.25,0.,0.,0))
    def test_fail_closed(self):
        for f in [lambda:scope(self.inv,"adaptive",["unknown"]),
                  lambda:scope(self.inv+self.inv,"full"),
                  lambda:adam_step(self.state,{"b":.1},("a",)),
                  lambda:adam_step(self.state,{"a":float("nan")},("a",)),
                  lambda:restore(b"{}","bad")]:
            with self.assertRaises(ValueError):f()
