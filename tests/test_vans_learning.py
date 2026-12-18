import unittest
from vincent.lab.discovery import fit,repair
from vincent.lab.engine import unpack
from vincent.lab.language import apply,challenge,execute,fit as learn,decode,PHRASES
from vincent.lab.tasks import build


class Correction(unittest.TestCase):
    def test_simplify(self):
        t,d = (unpack(build("trading",s)) for s in ("train","dev"))
        s = dict(model=fit(*t,["hinge","product"]))
        r = repair(t,d,s)
        self.assertTrue(r["changed"])
        self.assertEqual(s["model"]["families"],["product"])
        self.assertEqual(r["after_exact"],96)

    def test_escape(self):
        t,d = (unpack(build("motion",s)) for s in ("train","dev"))
        s = dict(model=fit(*t,["cubic","switch","hinge"]))
        r = repair(t,d,s)
        self.assertTrue(r["changed"])
        self.assertEqual(r["after_exact"],96)

    def test_witness(self):
        p = challenge([0,1,2])
        self.assertEqual(len({tuple(apply(i,p)) for i in range(3)}),3)

    def test_program(self):
        net = learn(2234)
        self.assertEqual(decode(net,[forms[0] for forms in PHRASES]),list(range(len(PHRASES))))
        self.assertEqual(execute(net,"drop last then sort descending then double each",[1,4,2])["result"],[8,2])
        with self.assertRaises(ValueError):
            execute(net,"drop all files",[1,4,2])
