"""Run as python -m experiments.v9b_engine.tests in a dedicated process."""
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from .resources import enter, ensure, memory, LIMIT, budget, GIB, GITHUB_MAX_LIMIT, cpu_profile

if __name__=='__main__':
    enter(4)

import torch
from .bench import torch_update
from .checkpoint import Journal
from .fit import session,load_student,export_student
from .objective import objective,fractions
from .remat import WeightTape
from .train import Trainer,Policy
from .workload import fixture,stress,tensors
from .workspace import Workspace
from experiments.v9b_r3.cpu_inference_bench import bench_tokenizer


def small(seed=18):
    return fixture(.04,seed)[0]


def signature(row):
    return tuple(row[k] for k in ('loss','norm','gradient','weights','moments'))


class Training(unittest.TestCase):
    def test_five_backends_against_conventional_adamw(self):
        batches=[stress(2,12,9+i) for i in range(2)]
        model=small()
        ref=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False,fused=False)
        reference=[signature(torch_update(model,ref,x,y,(),True)) for x,y in batches]
        for backend,cuts,store in [('native',(),'ram'),('tape',(1,),'ram'),
                                   ('fused_tape',(),'ram'),('workspace',(),'ram'),
                                   ('workspace',(0,1,2),'paged'),('selective',(),'ram')]:
            with self.subTest(backend=backend,cuts=cuts,store=store):
                m=small()
                m.eval().requires_grad_(False)
                frozen=tensors(m.named_buffers())
                with Trainer(m,Policy(backend,cuts,store,micro=2)) as tr:
                    for (x,y),want in zip(batches,reference):
                        row=tr.update(x,y,audit=True)
                        self.assertEqual(signature(row),want)
                        self.assertEqual(len(row['nonzero']),395)
                        self.assertEqual(len(row['changed']),395)
                    self.assertEqual(set(tr.opt.count.values()),{2})
                    if store=='paged':
                        self.assertEqual(tr.opt.resident,0)
                self.assertEqual(frozen,tensors(m.named_buffers()))
                self.assertFalse(m.training or any(p.requires_grad or p.grad is not None for p in m.parameters()))
                self.assertFalse(any('forward' in vars(b) or '_get_weight' in vars(b) for b in m.modules()))

    def test_eliminate_first_chunk_prepass_exactly(self):
        x,y=stress(5,12)
        y[0,:-1]=-100
        y[2,1:]=x[2,1:]
        for cuts,pad,micro in [((),None,2),((0,1,2),0,2),((1,),0,5)]:
            if pad==0:
                x[1,10:]=0
                y[1,10:]=-100
            results=[]
            for defer in [False,True]:
                with Trainer(small(),Policy('selective',cuts,pad_id=pad,micro=micro,
                                             defer_routes=defer)) as tr:
                    results.append(signature(tr.update(x,y,audit=True)))
            self.assertEqual(results[0],results[1])

    def test_pin_automatic_microbatch_across_updates(self):
        with Trainer(small(),Policy('native')) as tr:
            with patch.object(tr,'plan',side_effect=[3,1]) as plan:
                self.assertEqual([tr.update(*stress(4,8))['micro'] for _ in range(2)],[3,3])
                plan.assert_called_once_with(4,8)

    def test_uneven_accumulation(self):
        # Unequal supervised tokens. Averages of local CEs and router frequencies are wrong.
        m=small()
        x,y=stress(5,17)
        y[0,:-1]=-100
        y[1,:-3]=-100
        y[2,1:]=x[2,1:]
        expected=m(x,labels=y)['loss']
        expected.backward()
        grads={k:v.grad.clone() for k,v in m.named_parameters()}
        chunks=list(zip(x.split(2),y.split(2)))
        with torch.no_grad():
            naive=sum(float(m(a,labels=b)['loss']) for a,b in chunks)/len(chunks)
        self.assertGreater(abs(naive-expected.item()),1e-4)
        m.zero_grad(set_to_none=True)
        counts=fractions(m,chunks,None)
        total=0.
        for a,b in chunks:
            term=objective(m,a,b,int(y.ne(-100).sum()),x.numel(),counts,cuts=(0,2))
            term.backward()
            total+=term.item()
        self.assertAlmostEqual(total,expected.item(),places=5)
        for n,p in m.named_parameters():
            torch.testing.assert_close(p.grad,grads[n],atol=2e-6,rtol=2e-5)

    def test_pad_equivalence_and_supervised_projection(self):
        m=small()
        x,y=stress(3,16)
        x[1,12:]=0
        y[1,12:]=-100
        n=int(y.ne(-100).sum())
        positions=int(x.ne(0).sum())
        def grad(chunks,head):
            m.zero_grad(set_to_none=True)
            counts=fractions(m,chunks,0)
            for a,b in chunks:
                objective(m,a,b,n,positions,counts,pad_id=0,head=head).backward()
            return torch.cat([p.grad.flatten() for p in m.parameters()])
        actual=grad([(x,y)],'supervised')
        trimmed=[(x[i:i+1,:k],y[i:i+1,:k]) for i,k in enumerate([16,12,16])]
        torch.testing.assert_close(actual,grad(trimmed,'all'),atol=2e-6,rtol=2e-5)

    def test_family_coverage_and_inactive_freeze(self):
        for schedule in ('blocks','rotate','thaw'):
            m=small()
            with Trainer(m,Policy('native',cuts=(0,1,2),schedule=schedule)) as tr:
                touched=set()
                for active in tr.groups:
                    held={n:p.clone().detach() for n,p in tr.params.items() if n not in active}
                    row=tr.update(*stress(1,16),audit=True)
                    self.assertEqual(set(row['changed']),set(active))
                    self.assertEqual(set(row['nonzero']),set(active))
                    touched.update(active)
                    self.assertTrue(all(torch.equal(tr.params[n],p) for n,p in held.items()))
                self.assertEqual(touched,set(tr.params))

    def test_freeze_version_and_storage_guards(self):
        m=small()
        with Workspace(m).active() as slab:
            x=torch.randn(1,8,128,requires_grad=True)
            b,kind=slab.modules[0]
            z=b(x).sum()
            q=next(t for k,t in b.named_buffers() if k.endswith('_q'))
            q.add_(0)
            with self.assertRaisesRegex(RuntimeError,'inplace|modified'):
                z.backward()
        tape=WeightTape()
        a=torch.ones(10)
        saved=tape.pack(a)
        a.add_(1)
        with self.assertRaisesRegex(ValueError,'modified'):
            tape.unpack(saved)

    def test_buffer_mutation_and_policy_stability(self):
        m=small()
        with Trainer(m) as tr:
            with torch.no_grad():
                next(m.buffers()).add_(0)
            with self.assertRaisesRegex(ValueError,'frozen buffers'):
                tr.update(*stress(1,12))
            self.assertEqual(tr.completed,0)

    def test_paged_moment_integrity_and_poison(self):
        with Trainer(small(),Policy('native',optimizer='paged')) as tr:
            tr.update(*stress(1,8))
            tr.opt.file.seek(0)
            tr.opt.file.write(b'bad state')
            with self.assertRaisesRegex(ValueError,'integrity'):
                tr.update(*stress(1,8))
            with self.assertRaisesRegex(ValueError,'restore'):
                tr.update(*stress(1,8))

    def test_invalid_policy_inventory_and_inputs(self):
        for kw in [dict(lr=float('nan')),dict(cuts=(1,1)),dict(optimizer='bf16'),
                   dict(micro=-1),dict(schedule='never'),dict(cuts=(-1,)),dict(clip=float('inf'))]:
            with self.assertRaises(ValueError):
                Policy(**kw)
        m=small()
        m.layers[1].top_k=8
        with self.assertRaisesRegex(ValueError,'dense'):
            Trainer(m)
        with Trainer(small(),Policy('native',pad_id=0)) as tr:
            x,y=stress(2,8)
            bad=x.clone()
            bad[:,2]=0
            for a,b in [(x,x),(x,y.roll(1,1)),(x.float(),y),(x,y[:1]),(bad,y),
                        (x,torch.full_like(y,-100))]:
                with self.assertRaises(ValueError):
                    tr.update(a,b)
            self.assertEqual(tr.completed,0)

    def test_nonfinite_no_update(self):
        m=small()
        with Trainer(m,Policy('native')) as tr:
            with torch.no_grad():
                m.embed.weight[1,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'nonfinite'):
                tr.update(*stress(1,8))
            self.assertFalse(tr.opt.count)

    def test_limits_thread_safeguards_and_lifecycle(self):
        self.assertLessEqual(memory()['peak_virtual'],ensure())
        self.assertEqual(budget('bounded', 16*GIB), LIMIT)
        self.assertEqual(budget('github-public', 16*GIB), GITHUB_MAX_LIMIT)
        self.assertEqual(budget('github-public', 8*GIB), 6*GIB)
        self.assertEqual(budget('github-public', GIB), 0)
        with patch.dict(os.environ, VINCENT_CPU_PROFILE='github-public', GITHUB_ACTIONS='false'):
            with self.assertRaises(ValueError):
                cpu_profile()
        with self.assertRaises(ValueError):
            enter(5)
        with patch.dict(os.environ,NUMBA_THREADING_LAYER='omp'):
            with self.assertRaises(ValueError):
                ensure()
        m=small()
        with Trainer(m) as tr:
            with self.assertRaisesRegex(ValueError,'already active'):
                with Trainer(m):
                    pass
            with patch('experiments.v9b_engine.train.room',return_value=0):
                with self.assertRaisesRegex(ValueError,'headroom'):
                    tr.plan(5,8)
            with torch.no_grad(),self.assertRaisesRegex(ValueError,'grad mode'):
                tr.update(*stress(1,8))
        import numba
        self.assertEqual(numba.threading_layer(),'workqueue')
        with self.assertRaises(ValueError):
            tr.update(*stress(1,8))


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def go(self,n,folder='student',schedule='full',store='ram',seed=42,fault=None,inputs=None):
        x,y=inputs or stress(6,12)
        return session(small(),x,y,policy=Policy('native',schedule=schedule,optimizer=store,micro=1),
                       journal=self.root/folder,total_steps=n,batch_size=2,
                       tokenizer_hash='0'*64,seed=seed,fault=fault)

    def matches(self,a,b):
        for k in ('metadata','identity','weights','moments','counts','completed'):
            self.assertEqual(a[k],b[k],k)

    def test_resume_all_schedules_and_stores(self):
        for s,opt in [('rotate','paged'),('blocks','sgd'),('thaw','ram')]:
            goal=6 if s=='blocks' else 4
            expected=self.go(goal,s+'-ref',s,opt)
            self.go(2,s,s,opt)
            got=self.go(goal,s,s,opt)
            self.matches(expected,got)
            self.assertEqual(got['resumed'],2)
            self.assertEqual(len(list((self.root/s).glob('g-*'))),2)

    def test_fault_before_and_after_rename(self):
        expected=self.go(3,'ref')
        for point,resume in [('before_publish',1),('after_publish',2)]:
            self.go(1,point)
            def fail(where):
                if point==where:
                    raise InterruptedError()
            with self.assertRaises(InterruptedError):
                self.go(2,point,fault=fail)
            actual=self.go(3,point)
            self.matches(expected,actual)
            self.assertEqual(actual['resumed'],resume)

    def test_fallback_and_no_silent_restart(self):
        expected=self.go(2)
        path=self.root/'student'
        latest=max(path.glob('g-*'))
        next(latest.glob('part-*')).write_bytes(b'corrupt')
        actual=self.go(2)
        self.assertEqual(actual['resumed'],1)
        self.assertEqual(actual['recovered_older_generations'],1)
        self.matches(expected,actual)
        self.assertTrue(list(path.glob('g-000000000001-*')))
        for marker in path.glob('g-*/COMPLETE'):
            marker.write_bytes(b'x'*64)
        with self.assertRaisesRegex(ValueError,'no verified'):
            self.go(3)

    def test_reject_changed_binding_or_rewind(self):
        self.go(2)
        for args in (dict(seed=43),dict(schedule='thaw'),dict(store='paged'),dict(inputs=stress(6,12,7))):
            with self.assertRaisesRegex(ValueError,'identity'):
                self.go(3,**args)
        with self.assertRaisesRegex(ValueError,'rewind'):
            self.go(1)

    def test_exclusive_and_symlink(self):
        run='0'*64
        with Journal(self.root,run):
            with self.assertRaises(BlockingIOError):
                with Journal(self.root,run):
                    pass
        p=self.root/'link'
        p.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError,'unsafe'):
            with Journal(p,run):
                pass

    def test_reject_invalid_staging_before_publish(self):
        with patch('experiments.v9b_engine.checkpoint.save_file',
                   side_effect=lambda buf,name:Path(name).write_bytes(b'wrong')):
            with self.assertRaises(Exception) as e:
                self.go(1)
        self.assertIn('header',str(e.exception).lower())
        self.assertFalse(list((self.root/'student').glob('g-*')))

    def test_reap_only_identified_staging_data(self):
        key='5'*64
        owned=self.root/f'.partial-{key}-{"a"*32}'
        foreign=self.root/f'.partial-{"b"*64}-{"a"*32}'
        for directory in (owned,foreign):
            directory.mkdir()
            (directory/'part-0001.safetensors').write_bytes(b'partial')
        with Journal(self.root,key):
            self.assertFalse(owned.exists())
            self.assertTrue(foreign.exists())

    def test_failed_native_export_is_invisible(self):
        out=self.root/'standalone'
        with patch('vincent.neural_fusion.vincent_native.architecture.save_vincent_checkpoint',
                   side_effect=OSError('storage full')):
            with self.assertRaises(OSError):
                export_student(small(),bench_tokenizer(),out,'fixture')
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob('.export-*')))

    def test_export_roundtrip(self):
        m=small()
        tok=bench_tokenizer()
        out=self.root/'standalone'
        pin,_=export_student(m,tok,out,'fixture')
        with self.assertRaises(ValueError):
            export_student(m,tok,out,'fixture')
        with self.assertRaisesRegex(ValueError,'parent mismatch'):
            load_student(out,'0'*64)
        reloaded,tok2,_,_=load_student(out,pin)
        self.assertEqual(tok.sha256(),tok2.sha256())
        self.assertEqual(tensors(m.state_dict().items()),tensors(reloaded.state_dict().items()))


if __name__=='__main__':
    unittest.main(verbosity=2)
