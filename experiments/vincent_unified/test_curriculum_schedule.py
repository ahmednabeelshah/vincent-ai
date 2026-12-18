import unittest
from .curriculum import Record
from .curriculum_schedule import stage_plan

def rows():
    return [Record("a",f"{i:064x}",f"{100+i:064x}",1 if i<=4 else 2,
                   "answer",True,"train" if i<=8 else "heldout") for i in range(1,10)]

class Schedule(unittest.TestCase):
    def test_replay_and_identity(self):
        plan,pin=stage_plan(rows(),2,batch_size=4,updates=8,replay_per_batch=2,seed=7,trace=True)
        self.assertEqual((plan,pin),stage_plan(rows(),2,batch_size=4,updates=8,replay_per_batch=2,seed=7,trace=True))
        for batch in plan["batches"]:
            self.assertEqual(sum(int(x,16)<=4 for x in batch),2)
            self.assertTrue(all(1<=int(x,16)<=8 for x in batch))
        self.assertNotEqual(pin,stage_plan(rows(),2,batch_size=4,updates=8,replay_per_batch=2,seed=8,trace=True)[1])
    def test_missing_replay(self):
        with self.assertRaisesRegex(ValueError,"replay"):
            stage_plan(rows(),1,batch_size=4,updates=8,replay_per_batch=2,seed=7,trace=True)
