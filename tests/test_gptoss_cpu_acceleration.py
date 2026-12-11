import random
import pytest
import torch
from vincent.gptoss import packing
from vincent.gptoss.cpu_accel import worker_count
from vincent.gptoss.trainer import MicroBatchStream

@pytest.mark.parametrize("backend,use_arrow", [("numpy",False),("numba",False),("numpy",True)])
def test_optimized_packing_exact(backend,use_arrow):
    if backend=="numba": pytest.importorskip("numba")
    if use_arrow: pytest.importorskip("pyarrow")
    rng=random.Random(17)
    examples=[]
    for i in range(100):
        n=rng.randint(0,32)
        ids=[rng.randrange(300) for _ in range(n)]
        labels=[v if j%3 else -100 for j,v in enumerate(ids)]
        examples.append({"input_ids":ids,"labels":labels})
    ref=packing.pack(examples,32,999)
    opt=packing.pack_optimized(examples,32,999,backend=backend,use_arrow=use_arrow)
    for k in ("input_ids","labels","position_ids","doc_ids"):
        assert torch.equal(getattr(ref,k),getattr(opt,k)),k
    assert ref.n_docs==opt.n_docs
    for k in ref.masks(8):
        assert torch.equal(ref.masks(8)[k],opt.masks(8)[k])

def test_empty_and_invalid():
    assert packing.pack_optimized([],16,0).input_ids.shape==(0,16)
    with pytest.raises(ValueError): packing.pack_optimized([{"input_ids":[1,2],"labels":[1]}],16,0)
    with pytest.raises(ValueError): packing.pack_optimized([{"input_ids":[1]*17,"labels":[1]*17}],16,0)

def test_stream_repeatable_and_lazy():
    observed=[]
    def make():
        for n in (1,2,3):
            observed.append(n)
            yield {"labels":torch.tensor([[0,n]])}
    stream=MicroBatchStream([1,1,1],make)
    assert observed==[]
    assert len(list(stream))==3
    assert observed==[1,2,3]
    assert len(list(stream))==3
    assert observed==[1,2,3,1,2,3]

def test_worker_bound():
    assert 1 <= worker_count("auto") <= 4
    with pytest.raises(ValueError): worker_count(9)

def test_parallel_encoding_matches_serial(monkeypatch):
    from vincent.gptoss import pipeline
    class Tok:
        is_fast=True
    def encode(row,tok,sp):
        if row["n"]==0: raise ValueError("no supervision")
        n=row["n"]
        return {"input_ids":list(range(n)),"labels":[-100]+list(range(1,n))}
    monkeypatch.setattr(pipeline.HM,"encode_example",encode)
    rows=[{"n":i%17} for i in range(200)]
    assert pipeline.encode_rows(rows,Tok(),12,workers=1)==pipeline.encode_rows(rows,Tok(),12,workers=4)
