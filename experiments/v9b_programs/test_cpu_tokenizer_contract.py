"""Regression tests run by the existing pinned reviewed-research CI."""
import unittest
import os
import tempfile
import hashlib
from pathlib import Path
from experiments.v9b_r3.frozen_parent_diagnostic import answer_span
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from experiments.v9b_r3.cpu_acceleration import verified_hashes

class CPUContracts(unittest.TestCase):
    def test_actual_two_token_suffix(self):
        examples=["ANSWER: -1.25","ANSWER: 0","ANSWER: 12345.6789","ANSWER: 1","ANSWER: 2/3"]
        for tok in (VincentNeutralTokenizer([]),VincentNeutralTokenizer.train(examples*4,num_merges=16)):
            for text in examples:
                ids,p=answer_span(tok,"Boundary check",text,512)
                self.assertEqual(ids[-2:],[tok.special_to_id["<|vincent_end|>"],tok.eos_token_id])
                self.assertEqual(tok.decode(ids[p:-2]),text)
                self.assertEqual(len(ids[p:-2]),len(list(range(p-1,len(ids)-3))))
                self.assertEqual(len(ids[p:-2])-1,len(ids)-p-3)
    def test_exact_worker_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=[Path(tmp)/str(i) for i in range(4)]
            for i,f in enumerate(p): f.write_bytes(bytes([i])*1048576)
            expected=[hashlib.sha256(f.read_bytes()).hexdigest() for f in p]
            actual,report=verified_hashes(p,4)
            self.assertEqual(actual,expected)
            self.assertTrue(1<=report["workers"]<=4)

    @unittest.skipUnless(os.environ.get("VINCENT_CPU_KERNEL_TESTS")=="1","optional CPU kernel dependency test")
    def test_all_rank_kernels_exact(self):
        import torch
        from experiments.v9b_r3.cpu_acceleration import rank_kernels,select_rank_kernel
        torch.set_num_threads(2)
        methods=rank_kernels(2)
        self.assertTrue({"torch_eager","numpy","numba_jit","numba_parallel","torch_jit"}.issubset(methods))
        for rows,width in ((3,8),(7,17),(1,2)):
            logits=(torch.arange(rows*width).reshape(rows,width)%5).float()-2
            target=torch.arange(rows,dtype=torch.long)%width
            expected=(logits>logits.gather(1,target[:,None])).sum(1)+1
            for name,method in methods.items():
                with self.subTest(name=name,shape=(rows,width)):
                    self.assertTrue(torch.equal(method(logits,target),expected))
        selected,report=select_rank_kernel(logits,target,2,expected_calls=20)
        self.assertTrue(torch.equal(selected(logits,target),expected))
        self.assertTrue(report[report["selected"]]["exact"])

if __name__=="__main__":
    unittest.main()
