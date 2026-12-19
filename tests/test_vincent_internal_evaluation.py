import unittest
from dataclasses import replace
from experiments.vincent_unified.internal_evaluation import (
    SKILLS,build_tasks,panel_id,prompt_panel,correct,score_outputs,compare)


class InternalEvaluation(unittest.TestCase):
    def setUp(self):
        self.tasks=build_tasks(71901)
        self.a="a"*64
        self.b="b"*64

    def replies(self, truth=True):
        return [dict(id=t.id,text=t.answer if truth else "not an answer",terminated=True) for t in self.tasks]

    def test_panel_is_deterministic_disjoint_and_balanced(self):
        self.assertEqual(self.tasks,build_tasks(71901))
        self.assertNotEqual(panel_id(self.tasks),panel_id(build_tasks(71902)))
        self.assertEqual(len(self.tasks),24)
        for skill in SKILLS:
            self.assertEqual(sum(t.skill==skill and t.split=="retention" for t in self.tasks),2)
        for row in prompt_panel(self.tasks)["tasks"]:
            self.assertEqual(set(row),{"id","prompt"})

    def test_exact_generated_answer_scoring(self):
        n=next(t for t in self.tasks if t.kind=="integer")
        l=next(t for t in self.tasks if t.kind=="literal")
        self.assertTrue(correct(n,"ANSWER: "+n.answer))
        self.assertFalse(correct(n,n.answer+" or 999"))
        self.assertFalse(correct(n,n.answer+".0"))
        self.assertFalse(correct(n,"The answer is "+n.answer))
        self.assertFalse(correct(l,l.answer.lower()))
        self.assertFalse(correct(l,l.answer+" "+l.answer))
        self.assertTrue(correct(l,l.answer))
        rows=self.replies()
        rows[0]["terminated"]=False
        s=score_outputs(self.tasks,rows,model_sha256=self.a)
        self.assertTrue(s["rows"][0]["answer_correct"])
        self.assertFalse(s["rows"][0]["correct"])

    def test_id_based_pairing_and_reject_forgetting(self):
        base=self.replies(False);base[4]["text"]=self.tasks[4].answer
        cand=self.replies(False);cand[0]["text"]=self.tasks[0].answer
        a=score_outputs(self.tasks,base,model_sha256=self.a)
        b=score_outputs(self.tasks,list(reversed(cand)),model_sha256=self.b)
        result=compare(self.tasks,a,b)
        self.assertEqual(result["paired"]["overall"],dict(wins=1,regressions=1))
        self.assertEqual(result["paired"]["retention"]["regressions"],1)
        self.assertFalse(result["exploratory_improvement"])
        b=score_outputs(self.tasks,self.replies(),model_sha256=self.b)
        self.assertTrue(compare(self.tasks,a,b)["exploratory_improvement"])

    def test_lower_loss_without_accuracy_gain_is_rejected(self):
        a=score_outputs(self.tasks,self.replies(False),model_sha256=self.a,ce=dict(ce=4.,supervised_tokens=20))
        b=score_outputs(self.tasks,self.replies(False),model_sha256=self.b,ce=dict(ce=2.,supervised_tokens=20))
        self.assertFalse(compare(self.tasks,a,b)["exploratory_improvement"])

    def test_incomplete_duplicate_and_mismatched_decoding(self):
        with self.assertRaises(ValueError):score_outputs(self.tasks,self.replies()[:-1],model_sha256=self.a)
        r=self.replies();r[-1]=r[0]
        with self.assertRaises(ValueError):score_outputs(self.tasks,r,model_sha256=self.a)
        a=score_outputs(self.tasks,self.replies(),model_sha256=self.a)
        b=score_outputs(self.tasks,self.replies(),model_sha256=self.b)
        b["decode"]["max_new_tokens"]=3
        with self.assertRaises(ValueError):compare(self.tasks,a,b)
        with self.assertRaises(ValueError):panel_id([self.tasks[0],replace(self.tasks[1],semantic=self.tasks[0].semantic)])

    def test_actual_generation_adapter_with_public_toy_model(self):
        import torch
        from torch import nn
        from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
        from experiments.vincent_unified.internal_eval_native import evaluate_model
        tok=VincentNeutralTokenizer([])
        n=tok.vocab_size
        ans=tok.encode("Y")[0]
        assistant=tok.special_to_id["<|vincent_assistant|>"]
        end=tok.special_to_id["<|vincent_end|>"]

        class Toy(nn.Module):
            max_seq_len=256
            def __init__(self):
                super().__init__()
                self.p=nn.Parameter(torch.zeros(1))
            def forward(self,x):
                z=torch.full((*x.shape,n),-10.)
                target=torch.where(x==assistant,ans,end)
                z.scatter_(-1,target.unsqueeze(-1),10.)
                return {"logits":z}
        t=replace(next(t for t in self.tasks if t.skill=="logic"),answer="Y")
        score=evaluate_model(Toy(),tok,[t],self.a,lambda:None)
        self.assertTrue(score["rows"][0]["correct"])
        self.assertGreater(score["validation_ce"]["supervised_tokens"],0)
