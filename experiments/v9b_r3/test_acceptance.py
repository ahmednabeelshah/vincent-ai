import unittest
from acceptance import validate_lock, retention, preflight, REQUIRED, INV, digest, blind_scores
from evaluation import block_overlap

class Acceptance(unittest.TestCase):
    def test_fail_closed(self):
        with self.assertRaises(ValueError): validate_lock({})
        fixture={k:digest(k) for k in REQUIRED}
        fixture.update(panel=INV["blocked_panel"],parent=INV["parent"],eligible=True,disabled_exact=True,
                       all_development_gates=True,peer_kd=False,freeze_time=11)
        validate_lock(fixture)
        with self.assertRaises(ValueError): preflight(fixture,[],[],{"lock":digest("wrong")})
        with self.assertRaises(ValueError): blind_scores({}, {}, [], [], [], {},peer_kd=False,additional=("parent",))
    def test_no_compensation(self):
        self.assertFalse(retention({"a":True,"b":False},{"a":False,"b":True})["passed"])
        with self.assertRaises(ValueError): retention({"a":False},{"a":True})
        with self.assertRaises(ValueError): retention({"a":True},{"b":True})
    def test_leakage(self):
        with self.assertRaises(ValueError):
            block_overlap(["Ａ deposit of 316 arrived."],["A DEPOSIT of 19 arrived!"])
        with self.assertRaises(ValueError):
            block_overlap(["A courier placed four sealed items in the eastern box"],
                          ["Rewrite it. A courier placed four sealed items in the eastern box now"])
