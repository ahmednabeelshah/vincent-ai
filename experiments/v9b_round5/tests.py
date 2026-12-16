"""Run in a dedicated CPU process: python -m experiments.v9b_round5.tests."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .hardware import start, session, mirror, placement, GIB
if __name__ == '__main__':
    start(1)

import torch
from . import continuous
from .continuous import drive, Run, Stage, Policy, regress
from .curriculum import Pools, keys, prepare, make_row, stage_at
from .diagnostics import evaluate, probe, prompts_for
from .fixture import synthetic
from .learning import ARMS, update, objective, tensors, combine
from .performance import choose, decoder, select
from .run import check_inventory


def small(seed=13):
    m,t,data = synthetic(seed)
    data.dev = data.dev[:2]
    data.retention = data.retention[:2]
    return m,t,data


def record(i, split='train'):
    return dict(id=f'{split}{i}', provenance=dict(split=split,source_kind='generated_reference',family='F'),
                messages=[dict(role='user',content=f'add {i} to 17'),
                          dict(role='assistant',content=f'work\nANSWER: {i+17}')])


class Curriculum(unittest.TestCase):
    def test_parallel_partition_and_firewall(self):
        _,t,_ = small()
        forbid = keys('sum of 3 and 17')
        train = [record(i) for i in range(90)]
        val = [record(i,'validation') for i in range(80,130)]
        a,r = prepare(t,train,val,forbid,96,1)
        b,s = prepare(t,train,val,forbid,96,2)
        self.assertEqual((a.fingerprint(),r),(b.fingerprint(),s))
        self.assertEqual(r['train_overlap'],11)
        self.assertFalse(any('add 3 to 17' in p for p in prompts_for(t,a.current+a.replay)))
        with self.assertRaises(ValueError):
            prepare(t,[record(125,'validation')],val,forbid,96,1)

    def test_terminal_boundaries(self):
        _,t,_=small()
        row=make_row(t,record(2),80)
        self.assertEqual(t.decode(row.ids[row.answer:row.end]),'19')
        self.assertEqual(row.end,len(row.ids)-2)
        self.assertIsNone(make_row(t,record(2),8))
        item=record(3)
        item['messages'][0]['content']='<|vincent_end|>'
        with self.assertRaises(ValueError):
            make_row(t,item,96)

    def test_stage_sampling(self):
        _,_,data=small()
        stages=(Stage(4,1,.01,.001,2),Stage(2,3,.002,.0001))
        self.assertEqual(stage_at(stages,0),(0,1,.005))
        self.assertAlmostEqual(stage_at(stages,3)[2],.001)
        self.assertEqual(stage_at(stages,4),(1,3,.002))
        a,b=data.sample(4,0,1,(4,2),{})
        self.assertTrue(all(r.level==1 for r in a))
        self.assertTrue(all(r in data.replay for r in b))
        a,b=data.sample(5,5,3,(32,5),{})
        self.assertEqual((a,b),data.sample(5,5,3,(32,5),{}))
        self.assertNotEqual(a,data.sample(5,5,3,(32,5),{'current':{'LN':1}})[0])
        self.assertEqual(len({r.domain for r in a}),4)
        with self.assertRaises(ValueError):
            Pools(data.current,data.replay,data.dev,data.dev)

    def test_source_ledger_and_actual_inventory_rejection(self):
        from vincent.neural_fusion.vincent_native.training_and_datasets import build_29_dataset_readiness_ledger
        ledger=build_29_dataset_readiness_ledger()
        self.assertEqual((ledger['total_datasets'],ledger['admitted_external_datasets']),(29,0))
        m,t,data=small()
        with self.assertRaises(ValueError):
            check_inventory(m,t)
        with self.assertRaises(ValueError):
            evaluate(m,t,data.current[:1],2)


class Science(unittest.TestCase):
    def test_control_matches_native_loss_and_gradient(self):
        m,_,data=small()
        r=data.current[0]
        x=torch.tensor([r.ids])
        y=x.clone()
        y[:,:r.prompt]=-100
        original=m(x,labels=y)['loss']
        original.backward()
        baseline=tensors((name,p.grad) for name,p in m.named_parameters())
        m.zero_grad(set_to_none=True)
        loss,_=objective(m,r,ARMS['control'],0,round4=False)
        loss.backward()
        self.assertTrue(torch.equal(loss,original))
        self.assertEqual(baseline,tensors((name,p.grad) for name,p in m.named_parameters()))

    def test_round4_original_checkpoint_order(self):
        from torch.utils.checkpoint import checkpoint
        m,_,data=small()
        row=data.current[0]
        x=torch.tensor([row.ids])
        labels=x.clone()
        labels[:,:row.prompt]=-100
        h=m.embed(x)
        aux=h.new_zeros(())
        for layer in m.layers:
            def call(h,layer=layer):
                a,b,_=layer(h)
                return a,b
            h,a=checkpoint(call,h,use_reentrant=True,preserve_rng_state=True)
            aux=aux+a
        logits=m.lm_head(m.final_norm(h))
        ce=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,m.vocab_size),
                                              labels[:,1:].reshape(-1),ignore_index=-100)
        baseline=ce+.01*aux/len(m.layers)
        baseline.backward()
        want=tensors((k,p.grad) for k,p in m.named_parameters())
        m.zero_grad(set_to_none=True)
        got,_=objective(m,row,ARMS['control'],0,reference=True)
        got.backward()
        self.assertTrue(torch.equal(got,baseline))
        self.assertEqual(want,tensors((k,p.grad) for k,p in m.named_parameters()))

    def test_project_reference(self):
        p=torch.nn.Parameter(torch.tensor([0.,1.]))
        p.grad=torch.tensor([1.,0.])
        report=combine({'a':p},{'a':torch.tensor([-3.,4.])},True,.25)['a']
        self.assertAlmostEqual(report['cosine'],-.6)
        self.assertAlmostEqual(report['after'],0.)
        self.assertTrue(torch.equal(p.grad,torch.tensor([.25,3.])))

    def test_joint_replay_full_parity(self):
        results=[]
        for backend,cuts,storage in [('native',(),'ram'),('workspace',(0,1,2),'paged')]:
            m,_,data=small()
            frozen=tensors(m.named_buffers())
            with tempfile.TemporaryDirectory() as root,session(
                    m,Policy(backend,cuts,storage,micro=1),root) as tr:
                row=update(tr,data.current[:2],data.replay[:1],ARMS['joint'],1e-4,audit=True)
                self.assertEqual((row['changed'],row['connected']),(395,395))
                self.assertTrue(all(v['after']>=-1e-6 for v in row['groups'].values()))
                results.append(row)
            self.assertEqual(frozen,tensors(m.named_buffers()))
            self.assertTrue(all(not mod._forward_hooks for mod in m.modules()))
        self.assertEqual(*results)

    def test_probe_restores_and_reconstructs(self):
        m,t,data=small()
        before=tensors(m.state_dict().items())
        result=probe(m,data.dev[0],pairs=1)
        self.assertEqual((len(result['banks']),len(result['blocks']),len(result['interactions'])),(27,56,3))
        self.assertEqual(result['margin'],result['layers'][-1]['readout_margin'])
        self.assertEqual(before,tensors(m.state_dict().items()))
        self.assertEqual(evaluate(m,t,data.dev,3),evaluate(m,t,data.dev,3,decode=decoder('dynamic')))

    def test_per_item_regression(self):
        a={'token_ce':2.,'bits':[True,False]}
        b={'token_ce':1.,'bits':[False,True]}
        self.assertEqual(regress(dict(dev=a,retention=a),dict(dev=a,retention=b),.1),'retention')

    def test_decode_drift_forces_reference(self):
        m,t,data=small()
        def wrong(*a,**kw):
            return []
        result=evaluate(m,t,data.dev,3,decode=wrong)
        self.assertTrue(result['reference_fallback'])
        self.assertEqual(result['generated_hash'],evaluate(m,t,data.dev,3)['generated_hash'])

    def test_host_tuner_rejects_changed_gradient_even_if_faster(self):
        from .sweep import choose_host
        def screen(threads,proof):
            record=dict(name='fast',seconds=1/threads,verified=True,proof=proof)
            return dict(workload='a',threads=threads,train=[record],generate=[record],
                        selected=dict(train='fast',generate='fast'))
        self.assertEqual(choose_host([screen(1,'a'),screen(2,'a'),screen(4,'b')],3),2)

    def test_device_and_tuning_fail_closed(self):
        for size in (8,12,16,24):
            p=placement('auto',300<<20,500<<20,1<<30,size*GIB)
            self.assertEqual(p['device'],'cuda')
        self.assertEqual(placement('auto',1,1,1)['device'],'cpu')
        self.assertEqual(placement('auto',0,GIB,0,6*GIB)['device'],'hybrid')
        with self.assertRaises(ValueError):
            placement('cuda',GIB,GIB,4*GIB,8*GIB)
        with self.assertRaises(ValueError):
            with mirror(None,'cuda',GIB):
                self.fail('accelerator reached')
        r=dict(verified=True,seconds=10.,proof='ok')
        self.assertEqual(choose([dict(r,proof='bad',seconds=.01),dict(r,verified=False,seconds=.01),r],'ok'),r)
        with self.assertRaises(ValueError):
            select([dict(workload={'arm':'a'}),dict(workload={'arm':'b'})])


class Recovery(unittest.TestCase):
    cfg=Run((Stage(2,1,1e-6,1e-6),Stage(2,3,1e-6,1e-7)), 'joint',2,budget=3)
    policy=Policy('native',micro=1)

    def go(self,root,until=4,cfg=None,**kw):
        return drive(*small(),cfg or self.cfg,root,until=until,policy=self.policy,**kw)

    def test_reopen_deterministic_and_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ref=self.go(root/'all')
            half=self.go(root/'split',2)
            got=self.go(root/'split')
            self.assertEqual((half['completed'],got['resumed'],got['completed']),(2,2,4))
            self.assertEqual((got['weights'],got['scores']),(ref['weights'],ref['scores']))
            for folder in ('all','split'):
                path=sorted((root/folder/'journal').glob('g-*'))[-1]
                doc=json.loads((path/'manifest.json').read_text())
                self.assertEqual(set(doc['count'].values()),{4})
            with self.assertRaises(ValueError):
                self.go(root/'split',cfg=replace(self.cfg,seed=122))

    def test_interrupted_suffix_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.go(tmp,3)
            self.assertEqual((a['attempted'],a['completed']),(3,2))
            b=self.go(tmp)
            last=sorted((Path(tmp)/'journal').glob('g-*'))[-1]
            (last/'COMPLETE').write_text('a'*64)
            c=self.go(tmp)
            self.assertEqual((c['resumed'],c['skipped_corrupt']),(2,1))
            self.assertEqual(b['weights'],c['weights'])

    def test_atomic_fault(self):
        with tempfile.TemporaryDirectory() as tmp:
            first=self.go(tmp,2)
            save=continuous.Journal.save
            def abort(stage):
                if stage=='before_publish':
                    raise OSError('forced interruption')
            def fail(journal,tr,meta):
                return save(journal,tr,meta,fault=abort)
            with patch.object(continuous.Journal,'save',fail), self.assertRaises(OSError):
                self.go(tmp)
            self.assertEqual(self.go(tmp)['resumed'],first['completed'])

    def test_regression_restores_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=self.go(tmp,2)
            with patch.object(continuous,'regress',return_value='dev'):
                b=self.go(tmp)
            self.assertEqual((b['status'],b['completed'],b['weights']),('rolled_back',2,a['weights']))
            with self.assertRaises(ValueError):
                self.go(tmp)

    def test_nonfinite_before_first_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            m,t,d=small()
            before=tensors(m.named_parameters())
            def poison(tr,*args,**kwargs):
                with torch.no_grad():
                    next(tr.m.parameters()).fill_(float('nan'))
                raise FloatingPointError
            with patch.object(continuous,'update',poison):
                r=drive(m,t,d,self.cfg,tmp,policy=self.policy)
            self.assertEqual((r['status'],r['completed'],r['weights']),('rolled_back',0,before))

    def test_short_budget_no_unverified_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=self.go(tmp,seconds=1e-9)
            self.assertEqual((r['completed'],r['status']),(0,'time_limit'))


if __name__=='__main__':
    unittest.main(verbosity=2)
