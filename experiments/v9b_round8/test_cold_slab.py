"""Synthetic Actions experiment. Separate process for each arm."""
from pathlib import Path
import os
import time
from unittest import TestCase
import torch
from experiments.v9b_engine.resources import memory,require
from experiments.v9b_engine.workload import tensors,digest
from experiments.v9b_round6.lineage import _rng
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy,numeric_answer
from .cold_slab import scope,seal,compiled
from .engine import Engine,Plan
from .bench import fixture


class Scratch(TestCase):
    def test_storage_contract(self):
        with compiled(scratch_elements=39) as (kernel,_,_):
            s = torch.ones(3)
            q = torch.arange(39,dtype=torch.int8).reshape(3,13)
            with self.assertRaises(ValueError):
                kernel(q,s)
            with torch.inference_mode():
                v = kernel(q,s)
                self.assertTrue(torch.equal(q.float(),v))
                self.assertEqual(v.data_ptr(),kernel(q[:1],s[:1]).data_ptr())
                with self.assertRaises(ValueError):
                    kernel(torch.ones(3,14,dtype=torch.int8),s)

    def test_rotary_tables(self):
        m,tok,_ = fixture(611,.03)
        pin = seal(m,tok)
        m.layers[1].attn.rope_cos.zero_()
        self.assertNotEqual(seal(m,tok),pin)
        with Engine(m,Plan('experimental'),fixture=True).session() as e:
            with self.assertRaises(ValueError),scope(e,'torch',{}):
                self.fail('trainable parent')


def screen(emit,arm):
    require(arm in ('native','torch','simd'),'arm')
    scale,seed = .46,1616
    m,tok,_ = fixture(seed,scale)
    m.eval().requires_grad_(False)
    prompts = ['Ocean 101','Small pine 23','Short red line 57']
    engine = Engine(m,Plan('reference' if arm=='native' else 'experimental'),fixture=True)
    pin = seal(m,tok)
    trace,detail = [],{}
    def inspect(mod,args,out):
        if not trace:
            detail['first_forward_s'] = time.perf_counter()-start
        trace.append(tensors([('all',out['logits'])]))
    start = time.perf_counter()
    with engine.session(),m.register_forward_hook(inspect):
        with (torch.inference_mode() if arm=='native' else scope(engine,arm,detail)):
            begin = time.perf_counter()
            answers = batch_greedy(m,tok,prompts,batch_size=3,max_new_tokens=64)
            grades = [str(numeric_answer(o['generated_text'])) for o in answers]
            decode = time.perf_counter()-begin
    elapsed = time.perf_counter()-start
    require(trace and len(answers)==3 and seal(m,tok)==pin,'mutated model')
    proof = digest([trace,answers,grades,_rng()])
    path = Path(os.environ['RUNNER_TEMP'])/'matrix-ref'
    if arm=='native':
        with path.open('x') as out:
            out.write(proof)
    match = path.read_text()==proof
    tokens = sum(len(o['generated_ids']) for o in answers)
    emit('scratch',arm=arm,scale=scale,seed=seed,seconds=elapsed,decode_s=decode,
         tokens=tokens,tokens_s=tokens/elapsed,forwards=len(trace),matched=match,proof=proof,
         **detail,**memory())
    require(match,'first-pass mismatch')
