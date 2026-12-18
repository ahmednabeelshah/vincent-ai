import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from vincent.factory.contracts import stable_digest
from vincent.lab.cli import WEIGHTS, read, learn
from vincent.lab.discovery import matrix, predict
from vincent.lab.language import PHRASES, execute, decode


class Release(unittest.TestCase):
    def test_weights_bound(self):
        self.assertEqual(stable_digest(read(WEIGHTS/"skills.json")),
                         "474b6a2dc34fe9e1f87f451dc29c4db0618d53dbcf7f7505f4a4a4f83ca1098d")
        self.assertEqual(stable_digest(read(WEIGHTS/"language.json")),
                         "8ef45f60639cdd1c6a6f90e8f1682d15d62fa95e260ed74e63cd72668a13379a")

    def test_synthetic_signed_trading(self):
        # Vary price scales, include adverse funding credits and short moves.
        rng = random.Random(779882)
        rows = [[rng.randint(1,500),rng.randint(10000,50000),rng.randint(10000,50000),
                 rng.randint(0,125),rng.randint(-1000,1000)] for _ in range(512)]
        y = [q*(sell-f)-q*(buy+f)-u for q,buy,sell,f,u in rows]
        m = read(WEIGHTS/"skills.json")["models"]["trading"]
        self.assertEqual(predict(m,matrix(rows)).tolist(),y)

    def test_vocabulary_and_composition(self):
        model = read(WEIGHTS/"language.json")
        for k in range(3):
            self.assertEqual(decode(model,[forms[k] for forms in PHRASES]),list(range(12)))
        z = execute(model,"keep unique then sort descending then drop first then double values",
                    [1,1,3,-4,6,-7,3])
        self.assertEqual(z["result"],[6,2,-8,-14])

    def test_refuse_uncertain_candidate(self):
        with TemporaryDirectory() as temp:
            request = dict(name="impossible",columns=["a"],train=[[[i],0] for i in range(10)],
                           dev=[[[i],100] for i in range(10,20)])
            result = learn(request,temp)
            self.assertEqual(result["status"],"hold")
            self.assertFalse(list(Path(temp).rglob("skills.json")))

    def test_unsupervised_injection_refused(self):
        with self.assertRaises(ValueError):
            learn({"name":"../weights","train":[],"dev":[],"columns":["x"]},".")
