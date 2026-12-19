"""Public fixtures only; exercise the production tokenizer and split boundary."""
import unittest
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.neural_fusion.paired_checkpoint_eval import fresh_tasks
from experiments.v9b_r3.round45_data_boundary import remaining_prompts,deny_keys,select_rows,signatures,select_parity_rows

def row(n,family,prompt,split="train"):
    return {"id":str(n),"messages":[{"role":"user","content":prompt},{"role":"assistant","content":"ANSWER: 7"}],
            "provenance":{"split":split,"source_kind":"generated_reference","family":family}}

class DataBoundary(unittest.TestCase):
    def test_remaining(self):
        dev=fresh_tasks(seed=261219,per_family=4)
        self.assertEqual(remaining_prompts(dev),[x["prompt"] for i,x in enumerate(dev) if i%4])
        self.assertEqual(len(remaining_prompts(dev)),27)
    def test_actual_tokenizer_and_screen(self):
        for tok in (VincentNeutralTokenizer([]),VincentNeutralTokenizer.train(["ANSWER: 7"]*4,num_merges=6)):
            with self.subTest(merges=len(tok.merges)):
                deny=deny_keys([{"prompt":"What is 1 plus 2?"}],[row(99,"x","...","validation")])
                data=[row(1,"a","..."),row(2,"a","What is 1 plus 2?"),row(3,"a","Compute 3 times 9"),
                    row(4,"a","Compute 4 times 8"),row(5,"b","Margin for 5 USDT"),row(6,"c","Fee 6")]
                stats={}
                selected=select_rows(tok,data,deny,lambda:None,stats=stats)
                self.assertEqual([r.domain for r in selected],["a","b","c"])
                self.assertEqual(stats["unscreenable"],1)
                self.assertEqual(stats["overlap"],1)
                self.assertEqual(stats["duplicate_family"],1)
                for r in selected:
                    self.assertEqual(r.ids[-2:],(tok.special_to_id["<|vincent_end|>"],tok.eos_token_id))
                    self.assertEqual(tok.decode(r.ids[r.prompt:r.end]),"ANSWER: 7")
                    self.assertTrue(r.prompt<=r.answer<r.end)
    def test_parity_same_provenance_without_truncation(self):
        tok=VincentNeutralTokenizer([])
        data=[row(i,"one",p) for i,p in enumerate(["alpha "*30,"beta "*30,"gamma "*30])]
        stats={}
        selected=select_parity_rows(tok,data,signatures("unrelated closed prompt")[0],
                                    lambda:None,max_width=256,stats=stats)
        self.assertEqual(len(selected),3)
        self.assertEqual(stats["selected_domains"],1)
        self.assertTrue(stats["same_domain_fallback"])
        self.assertGreater(stats["widened"],0)
        for original,r in zip(data,selected):
            self.assertEqual(tok.decode(r.ids),tok.render_chat(original["messages"]))
            self.assertEqual(tok.decode(r.ids[r.prompt:r.end]),"ANSWER: 7")

    def test_parity_overlap_and_overlength_denied(self):
        tok=VincentNeutralTokenizer([])
        data=[row(1,"a","closed question"),row(2,"a","x"*400),
              row(3,"a","alpha"),row(3,"b","unrelated duplicate id"),
              row(4,"a","beta"),row(5,"a","gamma")]
        stats={}
        selected=select_parity_rows(tok,data,signatures("closed question")[0],
                                    lambda:None,max_width=256,stats=stats)
        self.assertEqual(len(selected),3)
        self.assertEqual(stats["overlap"],1)
        self.assertEqual(stats["too_long"],1)
        self.assertEqual(stats["duplicate_identity"],1)
        with self.assertRaisesRegex(ValueError,"foreign split"):
            select_parity_rows(tok,[row(1,"a","new prompt","validation")],
                               signatures("other prompt")[0],lambda:None,max_width=256,stats={})

    def test_foreign_split_denied(self):
        with self.assertRaisesRegex(ValueError,"foreign split"):
            select_rows(VincentNeutralTokenizer([]),[row(1,"a","new prompt","validation")],
                        signatures("other prompt")[0],lambda:None,stats={})
if __name__=="__main__":
    unittest.main()
