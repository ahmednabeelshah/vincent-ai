import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from experiments.foundation_learning import panels,FoundationCodec,WIDTH,ARMS,SEEDS,POS_PER_ARM
from experiments.foundation_lifecycle import claim,record,finalize,encode_state,recover
from vincent.vri.memory import ResearchMemory
from vincent.vri.neural_outcome import observations,fit,verify_proposal

class FoundationTests(unittest.TestCase):
    def test_one_digit_context_and_semantic_isolation(self):
        codec=FoundationCodec()
        for op in ("+","-"):
            a,b=(panels(op,s) for s in ("compact","verbose"))
            keys=[t.semantic_id for rows in a.values() for t in rows]
            self.assertEqual(len(keys),len(set(keys)))
            self.assertEqual(keys,[t.semantic_id for rows in b.values() for t in rows])
            self.assertEqual({t.answer for t in a["train"]},set("0123456789"))
            for block in (a,b):
                for rows in block.values():
                    for t in rows:
                        ids,labels=codec.encode_task(t,max_seq_len=WIDTH)
                        self.assertEqual(ids[-2:],[ord(t.answer),codec.EOS_ID])
                        self.assertEqual(sum(x!=-100 for x in labels),2)
                        self.assertLessEqual(len(ids),WIDTH)

    def test_claim_checkpoint_recovery_and_nonduplication(self):
        with TemporaryDirectory() as d:
            m=ResearchMemory(Path(d)/"source")
            h={"claim":"test only"}
            e,r=claim(m,1,h,ARMS)
            with self.assertRaisesRegex(ValueError,"uncertain"):
                claim(m,1,h,ARMS)
            result={"positions":e["reserved"],"wall_seconds":1.,"peak_rss_bytes":12}
            record(m,e,result)
            wire,digest=encode_state(m,1,"s","r")
            with self.assertRaisesRegex(ValueError,"binding"):
                recover(Path(d)/"bad",wire,digest,1,"wrong","r")
            restored=recover(Path(d)/"new",wire,digest,1,"s","r")
            ee,rec=claim(restored,1,h,ARMS)
            self.assertEqual(ee,e)
            self.assertEqual(rec["tokens_processed"],e["reserved"])
            finalize(restored,ee)
            self.assertEqual(restored.costs["total_experiments_run"],1)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                claim(restored,1,h,ARMS)

    def test_neural_state_and_acceptance_firewall(self):
        # Explicit synthetic unit fixture, not scientific performance evidence.
        data={"arm_records":{k:[{"seed":seed,"config":conf,
            "snapshots":[{"step":s,"development":{"exact":s/100.}} for s in (24,48,72,96)],
            "fresh":{"exact":0.}} for seed in SEEDS] for k,conf in ARMS.items()}}
        changed=copy.deepcopy(data)
        changed["arm_records"]["compact"][0]["fresh"]["exact"]=1.
        self.assertEqual(observations(data),observations(changed))
        p=fit(data)
        self.assertTrue(verify_proposal(p))
        self.assertNotEqual(p["state_digest"],p["initial_digest"])
        self.assertNotEqual(p["selected"],p["random"])
        bad=copy.deepcopy(p);bad["state_digest"]="0"*64
        with self.assertRaisesRegex(ValueError,"corruption"):
            verify_proposal(bad)

    def test_budget_rejects_before_claim(self):
        with TemporaryDirectory() as d:
            m=ResearchMemory(Path(d))
            with self.assertRaisesRegex(ValueError,"budget"):
                claim(m,1,{"claim":"oversize"},{str(i):{} for i in range(5)})
            self.assertFalse(m.strategy_updates)
