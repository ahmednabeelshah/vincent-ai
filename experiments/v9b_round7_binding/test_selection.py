import os,unittest
if os.getenv("GITHUB_ACTIONS")=="true":
    from experiments.v9b_engine.resources import enter
    enter(threads=2,limit=4*1024**3)
from .selection import pair_foils
from experiments.v9b_round5.curriculum import make_row
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
class SelectionTests(unittest.TestCase):
    def test_fit_only_matched_variant(self):
        tok=VincentNeutralTokenizer.train(["Add 2 and 3.","Add 4 and 3.","ANSWER: 5","ANSWER: 7"],num_merges=0)
        def item(i,p,v,split="train",variant="add"):
            raw=dict(id=i,record_id=i,prompt=p,answer=v,answer_kind="int",split=split,family="arithmetic",meta=dict(variant=variant))
            row=make_row(tok,dict(id=i,messages=[dict(role="user",content=p),dict(role="assistant",content="ANSWER: "+v)],provenance=dict(split=split,source_kind="synthetic_reference",family="arithmetic")),384)
            return row,row,raw
        a=item("1","Add 2 and 3.","5");b=item("2","Add 4 and 3.","7")
        pairs=pair_foils(tok,a,b)
        self.assertEqual(len(pairs),2)
        self.assertEqual(tok.decode(pairs[0][1].ids[pairs[0][1].prompt:-2]),"ANSWER: 7")
        close=item("3","Add 5 and 1.","6");close[2]["tolerance"]={"abs":"1"}
        with self.assertRaises(ValueError):pair_foils(tok,a,close)
        for bad in (a,item("2","Add 4 and 3.","5"),item("2","Add 4 and 3.","7","validation"),item("2","Add 4 and 3.","7",variant="subtract")):
            with self.assertRaises(ValueError):pair_foils(tok,a,bad)
if __name__=="__main__":unittest.main()
