import unittest
from dataclasses import replace
from unittest.mock import patch
import torch
from vincent.factory import CurriculumEngine
from experiments.trading_context_screen import (
    ARMS, WIDTH, MatchedContextCodec, representations, trading_trace, fresh,
)


class TradingContextTests(unittest.TestCase):
    def setUp(self):
        self.tasks = CurriculumEngine(master_seed=262801).build_split_panel(
            ["trading"], split="train", per_domain=12, complexity=2)

    def test_verified_signed_trace_and_tampering(self):
        self.assertTrue(any(int(t.answer)<0 for t in self.tasks))
        for t in self.tasks:
            full, compact = trading_trace(t)
            self.assertNotIn("ANSWER", compact)
            self.assertLess(len(compact), len(full))
        with self.assertRaisesRegex(ValueError,"invalid signed net"):
            trading_trace(replace(self.tasks[0], answer=str(int(self.tasks[0].answer)+1)))

    def test_context_no_truncation_and_equal_work(self):
        codec = MatchedContextCodec()
        for arm in ARMS:
            tasks = representations(self.tasks,arm)
            bx,by = codec.collate(tasks, include_trace=arm!="direct")
            self.assertEqual(bx.shape, (12,WIDTH))
            for t,x,y in zip(tasks,bx,by):
                prompt = [codec.BOS_ID]+codec.encode_text(t.prompt.rstrip()+" ")
                p = len(prompt)
                self.assertEqual(x[:p].tolist(),prompt)
                self.assertTrue(torch.all(y[:p]==-100))
                target = codec.encode_text((t.trace+" | ANSWER: " if arm!="direct" else "")+t.answer)+[codec.EOS_ID]
                self.assertEqual(y[p:p+len(target)].tolist(),target)
                self.assertTrue(torch.all(y[p+len(target):]==-100))
        with self.assertRaises(ValueError):
            codec.encode_task(replace(self.tasks[0],prompt="x"*WIDTH),include_trace=True)

    def test_fresh_panel_rejects_cross_split_semantic_collision(self):
        engine = CurriculumEngine(master_seed=262801)
        seen = engine.generate_one("arithmetic", split="train", index=0)
        engine.firewall.register(seen)
        collision = replace(seen, split="retention", problem_id="collision")
        valid = engine.generate_one("arithmetic", split="retention", index=1)
        self.assertNotEqual(seen.semantic_id,valid.semantic_id)
        with patch.object(engine, "generate_one", side_effect=[collision,valid]):
            self.assertEqual(fresh(engine,"retention","arithmetic",1),[valid])
        self.assertEqual(engine.firewall._semantic_split[seen.semantic_id],"train")
        self.assertNotIn("collision",engine.firewall._problem_split)

    def test_shuffled_control_and_lineage_binding(self):
        compact = representations(self.tasks,"compact")
        shuffled = representations(self.tasks,"shuffled")
        self.assertCountEqual([t.trace for t in compact],[t.trace for t in shuffled])
        self.assertTrue(all(a.trace!=b.trace for a,b in zip(compact,shuffled)))
        self.assertEqual([t.answer for t in compact],[t.answer for t in shuffled])
        self.assertEqual([t.semantic_id for t in compact],[t.semantic_id for t in shuffled])
        self.assertTrue(all(a.problem_id!=b.problem_id for a,b in zip(compact,shuffled)))


if __name__ == "__main__":
    unittest.main()
