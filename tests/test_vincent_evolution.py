import json
import time
import unittest
import numpy as np
from scripts import vincent_evolution as m
from scripts import vincent_evolution_runner as c

class Evolution(unittest.TestCase):
    def test_split_and_truth(self):
        for split in m.SPLITS:
            d,p,q=m.datasets(5,split,240)
            self.assertEqual(len(d),240)
            self.assertEqual(set(d),set(range(6)))
            self.assertFalse(np.array_equal(p,q))
        a=m.datasets(5,"train",240); b=m.datasets(5,"test",240)
        self.assertFalse(set(map(tuple,a[1]))&set(map(tuple,b[1])))
    def test_exact_checkpoint_and_optimizer(self):
        model=m.Model(m.Spec(),3)
        self.assertEqual(m.train(model,4,5,96,16),5)
        recovered=m.Model.unpack(model.pack())
        rows=m.datasets(8,"test",120)
        self.assertEqual(m.evaluate(model,rows)[0],m.evaluate(recovered,rows)[0])
        m.train(model,9,3,96,16);m.train(recovered,9,3,96,16)
        for a,b in zip(model.params,recovered.params): np.testing.assert_array_equal(a,b)
        self.assertEqual(model.step,8)
    def test_real_trial(self):
        model=m.Model(m.Spec(width=32),4)
        m.train(model,5,10,192,32)
        row,new=m.experiment(model,"rank",1,time.monotonic()+30,steps=10,n=192,ev=120,batch=32)
        self.assertEqual(row["status"],"COMPLETE")
        self.assertEqual(row["examples_seen"],1280)
        self.assertEqual(row["control_steps"],10)
        self.assertEqual(row["accepted"],new is not None)
        self.assertTrue(row["inherited"])
    def test_mutation_and_deadline(self):
        model=m.Model(m.Spec(),6)
        for op in m.MUTATIONS: m.mutate(model.spec,op,4).validate()
        self.assertEqual(m.train(model,8,10,96,16,time.monotonic()-1),0)
        self.assertEqual(m.experiment(model,"widen",1,time.monotonic()-1,steps=10,n=96,ev=120,batch=16),(None,None))
    def test_dedup_and_archive(self):
        s=c.initial();s["champion"]=m.Model(m.Spec(),3).pack()
        c.begin(s,1,"123","2026-12-19")
        self.assertEqual(c.begin(s,1,"123","2026-12-19"),True)
        for i in range(50):
            if s["run_trials"]==c.MAX_TRIALS:c.begin(s,s["run_number"]+1,str(124+i),"2026-12-19")
            row=dict(sequence=i+1,mutation="continue",status="COMPLETE",accepted=False,steps=2,examples_seen=32)
            c.record(s,row,None,0.1)
        c.validate(s);self.assertEqual(s["last_batch"]["end"],50)
        self.assertEqual(s["total"],50)
        with self.assertRaises(Exception):c.record(s,row,None,.1)
        s["finished"]=True
        self.assertFalse(c.begin(s,s["run_number"],s["run_id"],"2026-12-19"))
        self.assertFalse(c.route(s)["private_submitted"])
    def test_paired_statistic(self):
        self.assertEqual(m.paired_p(np.ones(10,dtype=bool),np.ones(10,dtype=bool)),1.)
        self.assertLess(m.paired_p(np.zeros(64,dtype=bool),np.ones(64,dtype=bool)),.001)
    def test_invalid_checkpoint(self):
        blob=m.Model(m.Spec(),2).pack();blob["sha256"]="0"*64
        with self.assertRaises(ValueError):m.Model.unpack(blob)

if __name__=="__main__":unittest.main()
