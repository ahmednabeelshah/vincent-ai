import unittest
from .design import new_tasks,lock_retention,compare,gate,qualification
class Contract(unittest.TestCase):
    def test_panels(self):
        p=new_tasks()
        self.assertEqual(len(p),24)
        self.assertEqual([r["panel"] for r in p],["transfer"]*12+["composition"]*12)
        self.assertEqual(len(set(r["prompt"] for r in p)),24)
        self.assertEqual({r["family"] for r in p},{"funding","margin","pnl","sizing"})
    def test_qualification(self):
        p=[dict(family=str(i%2),id=str(i)) for i in range(16)]
        self.assertEqual(len(lock_retention(p,[True]*16)),12)
        self.assertEqual(lock_retention(p,[True]*11+[False]*5),[])
        self.assertEqual(lock_retention([dict(family="one")]*16,[True]*16),[])
    def test_strict_gate(self):
        a=[True]*12+[False]*12+[True]*12
        b=[True]*12+[True]+[False]*11+[True]*12
        x=compare(a,b)
        self.assertTrue(gate(x,x))
        self.assertFalse(gate(compare(a,a),x))
        b[0]=False
        self.assertFalse(gate(compare(a,b),x))
        b[0]=True;b[-1]=False
        self.assertFalse(gate(compare(a,b),x))

    def test_combined_generator_family_budget(self):
        old=("funding","margin","microstructure","pnl","research","risk","scanner","sizing")
        structured=("add","subtract","multiply","divide","margin","pnl","funding","risk","scanner")
        def rows(families,tag):
            return [dict(id=f"{tag}-{f}-{i}",messages=[dict(content=f"{tag} {f} {i}")],provenance=dict(split="train",family=f,exact_answer="0")) for f in families for i in range(32)]
        pool=qualification(rows(old,"old"),rows(structured,"structured"),set())
        self.assertEqual(len(pool),90)
        self.assertEqual(len({r["family"] for r in pool}),12)
        self.assertEqual(sum(r["family"]=="scanner" for r in pool),24)
        self.assertEqual(len(lock_retention(pool,[True]*len(pool))),12)

    def test_actual_public_generator_qualification(self):
        from vincent.neural_fusion.arithmetic_continuation import curriculum
        from vincent.neural_fusion.structured_arithmetic import make_curriculum
        old, oldval, _ = curriculum()
        structured, structval = make_curriculum()
        known = {r["messages"][0]["content"] for r in oldval + structval}
        known.update(r["prompt"] for r in new_tasks())
        pool = qualification(old, structured, known)
        self.assertEqual(len(pool), 90)
        self.assertEqual(len({r["family"] for r in pool}), 12)
        self.assertFalse(known.intersection(r["prompt"] for r in pool))
        self.assertEqual(pool, qualification(old, structured, known))
        self.assertEqual(len(lock_retention(pool, [True]*len(pool))), 12)

    def test_reviewed_entry_bindings_and_transport(self):
        import ast, hashlib, tempfile
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]
        entry=root/"notebooks/research/cpu_r7_actual_disposable_comparison.py"
        nodes=ast.parse(entry.read_text()).body
        selected=[n for n in nodes if (isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=="SOURCE_PINS" for x in n.targets)) or (isinstance(n,ast.FunctionDef) and n.name in {"verify_repaired_sources","result_envelope"})]
        self.assertEqual(len(selected),3)
        ns={"hashlib":hashlib}
        exec(compile(ast.Module(body=selected,type_ignores=[]),str(entry),"exec"),ns)
        self.assertEqual(ns["verify_repaired_sources"](root),19)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"test.py"
            p.write_bytes(b"fixed")
            ns["SOURCE_PINS"]={"test.py":hashlib.sha1(b"blob 5"+bytes((0,))+b"fixed",usedforsecurity=False).hexdigest()}
            self.assertEqual(ns["verify_repaired_sources"](Path(tmp)),1)
            p.write_bytes(b"drift")
            with self.assertRaises(ValueError):ns["verify_repaired_sources"](Path(tmp))
            p.unlink()
            with self.assertRaises(ValueError):ns["verify_repaired_sources"](Path(tmp))
        report=ns["result_envelope"]("HOLD",{"optimizer_steps":0})
        self.assertEqual(report["quality_gate"]["result"]["optimizer_steps"],0)
        self.assertFalse(report["promotion_allowed"])

    def test_native_tokenizer_cohort_context_and_no_truncation(self):
        from .design import cohort,DOMAINS
        from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
        tok=VincentNeutralTokenizer([])
        def rows(length, omit=None):
            out=[]
            for f in DOMAINS:
                for i in range(3 if f==omit else 4):
                    q=f"Fictional test {f} {i}."
                    record=dict(id=q,messages=[dict(role="user",content=q),dict(role="assistant",content="x"*length+"\nANSWER: 1")],provenance=dict(split="train",source_kind="generated_reference",family=f))
                    out.append((record,dict(family=f,compact="ANSWER: 1")))
            return out
        for n,width in ((100,256),(280,384),(400,512)):
            report={}
            schedule,counts=cohort(tok,rows(n),lambda:None,report)
            self.assertEqual(report["cohort_selected_width"],width)
            self.assertEqual(set(counts.values()),{4})
            self.assertEqual(len(schedule),4)
            self.assertEqual(len({x.key for (x,_),y in schedule}|{y.key for _,y in schedule}),8)
            self.assertTrue(all(a.ids[:a.prompt]==b.ids[:b.prompt] and len(a.ids)>n for (a,b),_ in schedule))
        for inputs in (rows(550),rows(100,omit="sizing")):
            report={}
            schedule,_=cohort(tok,inputs,lambda:None,report)
            self.assertFalse(schedule)
            self.assertEqual(report["stage"],"COHORT_CAPACITY")
        report={}
        self.assertEqual(cohort(tok,rows(280),lambda:None,report)[0],cohort(tok,list(reversed(rows(280))),lambda:None,{})[0])
