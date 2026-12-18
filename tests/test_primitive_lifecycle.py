import tempfile
import unittest
from pathlib import Path
from experiments.primitive_lifecycle import (claim, set_pause, events, next_hypothesis,
    partition, tasks, Codec, GEN, WIDTH, MAX_CYCLES, TOTAL_CAP, SCHEMA)
from vincent.vri.memory import ResearchMemory


class PrimitiveLifecycleTests(unittest.TestCase):
    def test_immutable_receipt_replay_and_stale_writer(self):
        with tempfile.TemporaryDirectory() as d:
            a=ResearchMemory(Path(d)); b=ResearchMemory(Path(d))
            a.record_experiment(fingerprint="a",experiment_record={"tokens_processed":12})
            before=a.digest()
            a.record_experiment(fingerprint="a",experiment_record={"tokens_processed":12})
            self.assertEqual(a.digest(),before)
            self.assertEqual(a.costs["total_experiments_run"],1)
            with self.assertRaisesRegex(ValueError,"conflicting"):
                a.record_experiment(fingerprint="a",experiment_record={"tokens_processed":13})
            with self.assertRaisesRegex(ValueError,"stale"):
                b.record_hypothesis({"hypothesis_id":"stale"})
            self.assertEqual(ResearchMemory(Path(d)).digest(),before)

    def test_reservation_recovery_duplicates_and_pause(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); m=ResearchMemory(root)
            first,_=claim(m,1)
            with self.assertRaisesRegex(ValueError,"unreconciled"):
                claim(ResearchMemory(root),1)
            rec={"fingerprint":first["fingerprint"],"development_accuracy":{"candidate":0.1},
                 "tokens_processed":first["reserved_positions"]}
            m.record_experiment(fingerprint=first["fingerprint"],experiment_record=rec)
            # Simulate interruption after receipt but before terminal state.
            m=ResearchMemory(root)
            recovered,receipt=claim(m,1)
            self.assertEqual(recovered,first)
            self.assertEqual(receipt["fingerprint"],first["fingerprint"])
            m.record_strategy_update({"schema":SCHEMA,"state":"complete","cycle":1,
                                      "fingerprint":first["fingerprint"]})
            with self.assertRaisesRegex(ValueError,"duplicated"):
                claim(m,1)
            set_pause(m,True)
            with self.assertRaisesRegex(ValueError,"paused"):
                claim(ResearchMemory(root),2)
            m=ResearchMemory(root); set_pause(m,False)
            second,_=claim(m,2)
            self.assertNotEqual(first["fingerprint"],second["fingerprint"])
            self.assertTrue(second["hypothesis"]["trace"])
            self.assertEqual(sum(e["reserved_positions"] for e in events(m)
                                 if e["state"]=="claimed"),TOTAL_CAP)
            with self.assertRaises(ValueError):
                claim(m,MAX_CYCLES+1)

    def test_calibration_only_selection(self):
        a={"fingerprint":"abc","development_accuracy":{"candidate":0.1},
           "fresh_screen_accuracy":{"candidate":1.0}}
        b=dict(a,fresh_screen_accuracy={"candidate":0.0})
        self.assertEqual(next_hypothesis(2,a),next_hypothesis(2,b))
        c=dict(a,development_accuracy={"candidate":0.8})
        self.assertTrue(next_hypothesis(2,c)["composed"])

    def test_semantic_disjointness_and_no_truncation(self):
        codec=Codec()
        for composed in (False,True):
            t,d1,f1=partition(composed,1)
            t2,d2,f2=partition(composed,2)
            self.assertEqual(t,t2)
            rows=t+d1+f1+d2+f2
            all_plain=tasks(rows,"train","plain",composed)
            self.assertEqual(len({x.semantic_id for x in all_plain}),len(rows))
            for style in ("plain","explicit"):
                panel=tasks(rows,"train",style,composed)
                self.assertEqual([x.semantic_id for x in panel],[x.semantic_id for x in all_plain])
                for task in panel:
                    ids,labels=codec.encode_task(task,max_seq_len=WIDTH,include_trace=True)
                    self.assertLessEqual(len(ids),WIDTH)
                    self.assertLessEqual(sum(v!=-100 for v in labels),GEN)
                    self.assertLessEqual(1+len(codec.encode_text(task.prompt+" "))+GEN,WIDTH)
