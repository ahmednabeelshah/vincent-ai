import unittest
from .rates import RATES,schedule,choose_training_rate
class Rates(unittest.TestCase):
    def rows(self):
        return [dict(rate=r,calibration_id="same",scope="training_calibration",updates=8,parent_unchanged=True,before_value_nll=4.,after_value_nll=v,gradient_norm=1.,relative_update_norm=.001) for r,v in zip(RATES,(3.,2.,2.))]
    def test_rate_and_tie(self):
        self.assertEqual(choose_training_rate(self.rows())["rate"],1e-4)
        self.assertEqual(schedule(1e-4),(1e-4,)*8)
    def test_no_improvement(self):
        rows=self.rows()
        for r in rows:r["after_value_nll"]=4.
        self.assertEqual(choose_training_rate(rows)["status"],"HOLD_NO_TRAINING_SIGNAL")
    def test_fail_closed(self):
        for field,value in (("scope","evaluation"),("updates",7),("calibration_id","different"),("before_value_nll",5.),("relative_update_norm",float("nan")),("parent_unchanged",False)):
            rows=self.rows();rows[-1][field]=value
            with self.assertRaises(ValueError):choose_training_rate(rows)
        with self.assertRaises(ValueError):choose_training_rate(self.rows()[:-1])
        with self.assertRaises(ValueError):schedule(1e-2)
