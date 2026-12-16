import copy,json,random,unittest
from unittest.mock import patch
import torch
from . import tasks,native,compose,trace,rollout,compare,match,anchor,skills,analysis
from .curriculum import Schedule,balance
from .binding import HERE,step
from .tasks import panel,sample,SEEDS

class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model=native.fixture(345).eval()

    def test_binding_shortcut(self):
        def equivalent(a,b):
            return (a in 'AC')==(b in 'AC')
        self.assertTrue(all(not equivalent(*r.keys) for r in panel('lookup')))
        self.assertTrue(all(equivalent(*r.keys) for r in panel('names')))

    def test_progress_and_duplicates(self):
        s=Schedule(13)
        self.assertEqual(len(s.sample(0,False)[0]),16)
        self.assertEqual(len(s.sample(64,False)[0]),24)
        dev=sample('joint')[:2]
        for bad in [dev,panel('single')[:2],panel('lookup')[:2]]:
            with self.assertRaises(ValueError):
                s.feedback(bad,[1,1])
        with self.assertRaises(ValueError):
            s.feedback(s.pool[:2],[float('nan'),0])

    def test_mining(self):
        s=Schedule(13)
        rows=s.pool[:2]
        s.feedback(rows,[0,1000])
        new,old=s.sample(65,True)
        self.assertIn(rows[0],new)
        self.assertTrue(all(r in s.allowed for r in new))
        self.assertTrue(all(r in s.replay for r in old))
        self.assertEqual(s.report()['weakest'][0][0],rows[0].ops)

    def test_clipping(self):
        x=torch.ones(3,requires_grad=True)
        self.assertAlmostEqual(balance(x.sum(),4*x.sum(),[x]),.25)
        self.assertAlmostEqual(balance(x.sum(),20*x.sum(),[x]),.10)
        self.assertAlmostEqual(balance(x.sum(),.01*x.sum(),[x]),1.)

    def test_reproducible_update_and_teacher(self):
        teacher=copy.deepcopy(self.model).requires_grad_(False)
        start=native.fingerprint(teacher)
        states=[]
        for _ in range(2):
            m=copy.deepcopy(self.model)
            opt=anchor.optimizer(m)
            loss,_=compose.objective(m,teacher,Schedule(17),1,'credit',random.Random(2))
            step(m,opt,loss)
            states.append(native.fingerprint(m))
        self.assertEqual(states[0],states[1])
        self.assertNotEqual(states[0],start)
        self.assertEqual(native.fingerprint(teacher),start)

    def test_kl_new_vs_replay(self):
        teacher=copy.deepcopy(self.model).requires_grad_(False)
        m=copy.deepcopy(self.model)
        rows=list(panel('primitive')[:24])+list(panel('lookup')[:8])
        with torch.no_grad():
            code=native.TOK.encode(rows[0].ops)[0]
            m.embed.weight[code].mul_(-1)
        _,k,old,new,_=skills.loss_terms(m,teacher,rows)
        self.assertGreater(float(new.detach()),.001)
        self.assertAlmostEqual(float(old.detach()),0.,places=5)
        self.assertAlmostEqual(float((k-.75*new-.25*old).detach()),0.,places=5)

    def test_generated_state_no_oracle(self):
        calls=[]
        def simulate(m,queries):
            calls.append([r.prompt for r in queries])
            return [[native.ZERO+2,native.END]]
        with patch.object(rollout,'generate',side_effect=simulate):
            out=rollout.predict(None,['A1B0:B+-'],'carry')
        self.assertEqual(out,[[2,2]])
        self.assertEqual(calls,[['A1B0:B+'],['A1B2:B-']])

    def test_failed_format_never_recovers(self):
        rows=sample('joint')[:2]
        g=[[None,r.answer] for r in rows]
        out=rollout.measure(rows,g,'carry')
        self.assertEqual((out['correct'],out['invalid']),(0,2))

    def test_zero_feedback_and_reverse(self):
        def simulate(m,queries):
            return [[native.ZERO+3,native.END] for q in queries]
        for mode,last in [('detached','A1B0:B-'),('other','A3B0:B-'),('reverse','A1B3:B+')]:
            with patch.object(rollout,'generate',side_effect=simulate) as mock:
                rollout.predict(None,['A1B0:B+-'],mode)
                self.assertEqual(mock.call_args.args[1][0].prompt,last)

    def test_trace_boundary(self):
        r=panel('double')[0]
        data=trace.trace_row(r,r.trace[1])
        self.assertTrue(all(v==-100 for v in data['labels'][:12]))
        self.assertEqual(data['labels'][14],native.ZERO+r.answer)
        with self.assertRaises(ValueError):
            trace.trace_row(panel('joint')[0],1)

    def test_greedy_trace_vs_native(self):
        texts=[r.prompt for r in sample('joint')[:5]]
        for text,g in zip(texts,trace.greedy(self.model,texts)):
            y=self.model.generate(native.TOK,text,max_new_tokens=4)['generated_ids']
            self.assertEqual(y,g[:len(y)])

    def test_regression_beats_net_improvement(self):
        rows=panel('names')
        def rep(mask):
            n=mask.count('1')
            return dict(mask=mask,n=len(mask),correct=n,domains={'lookup':n} if n else {},
                        pairs=sum(a==b=='1' for a,b in zip(mask[::2],mask[1::2])))
        high,low=rep('1'*128),rep('0'*128)
        t={s:dict(before=dict(old=high),c=dict(x=high,old=high),b=dict(x=low)) for s in SEEDS}
        self.assertTrue(compare.summarize(rows,t,'c',['b'],'x',['old'])['screen_pass'])
        t[SEEDS[0]]['c']['old']=rep('0'+'1'*127)
        self.assertFalse(compare.summarize(rows,t,'c',['b'],'x',['old'])['screen_pass'])

    def test_actual_evidence(self):
        results=HERE/'results'
        receipt=json.loads((results/'summary.json').read_text())
        new=analysis.summarize_runs(results)
        self.assertEqual(json.loads(json.dumps(new)),receipt)
        self.assertFalse(receipt['promotion'])
        self.assertTrue(receipt['comparisons']['binding']['screen_pass'])
        for k in ('mine','credit','trace','placement','anchor','consolidation','freeze'):
            self.assertFalse(receipt['comparisons'][k]['screen_pass'])
