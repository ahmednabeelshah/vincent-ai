"""Public synthetic fixture; no private checkpoint access."""
import ast, hashlib, unittest
from pathlib import Path
from experiments.vincent_unified import owner_exploratory as pilot
ROOT=Path(__file__).resolve().parents[1]

class OwnerExperimentalTests(unittest.TestCase):
    def test_original_splits_and_oracles(self):
        train,dev,ret=pilot.corpus()
        self.assertEqual((len(train),len(dev),len(ret)),(32,12,8))
        self.assertEqual(len({r.prompt for r in train+dev+ret}),52)
        for r in train+dev+ret:
            a=r.index+3
            expected={"loop":sum(2*i for i in range(a)), "index":[a,a+4,a+7][-2],
                      "debug":next(n for n in range(a,a+3) if list(range(1,n))==list(range(1,a+1))),
                      "branch":a//2 if not a%2 else a+1,"retention":a+7}
            self.assertEqual(r.answer,expected[r.family])
        self.assertEqual(pilot.corpus_receipt()["external_dataset_rows"],0)

    def test_exact_score(self):
        train,_,_=pilot.corpus()
        self.assertEqual(pilot.score(train,[f"ANSWER: {r.answer}" for r in train])["correct"],32)
        self.assertEqual(pilot.score(train,[f"ANSWER: {r.answer} extra" for r in train])["correct"],0)
        self.assertEqual(pilot.score(train,["ANSWER: 99999"]*32)["correct"],0)

    def test_source_pins(self):
        src=(ROOT/"notebooks/research/cpu_v31_owner_exploratory.py").read_text()
        pins=ast.literal_eval(next(x.split("=",1)[1] for x in src.splitlines() if x.startswith("PINS=")))
        self.assertEqual(len(pins),58)
        for path,pin in pins.items():
            b=(ROOT/path).read_bytes()
            self.assertEqual(hashlib.sha1(b"blob "+str(len(b)).encode()+bytes((0,))+b,
                                        usedforsecurity=False).hexdigest(),pin,path)
        compile(src,"owner_notebook","exec")
        self.assertFalse(pilot.PLAN["promotion_allowed"] or pilot.PLAN["paid_compute"] or pilot.PLAN["gpu"])

    def test_native_contract_on_standin_restores_state(self):
        import torch
        from vincent.learning_core.arch import build_testbed
        from vincent.learning_core.encoding import digit_token_ids
        from vincent.learning_core.run_arm import get_tokenizer
        torch.set_num_threads(2)
        tok=get_tokenizer()
        model=build_testbed(tok,digit_token_ids(tok),seed=9,max_seq_len=160).base
        for p in model.parameters(): p.requires_grad_(False)
        before={k:v.clone() for k,v in model.state_dict().items()}
        rng=torch.random.get_rng_state().clone()
        result=pilot.run_experiment(model,tok,lambda:None)
        self.assertEqual(result["optimizer_steps"],16)
        self.assertEqual(result["baseline"]["development"]["n"],12)
        self.assertEqual(result["candidate"]["retention"]["n"],8)
        self.assertFalse(result["promotion_allowed"])
        self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()))

if __name__=="__main__":
    unittest.main()
