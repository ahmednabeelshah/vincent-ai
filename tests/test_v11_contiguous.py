import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from v10_bridge_alignment import TinyLM, fixed_eval, build_split, TRAIN_TEMPLATES
from vincent.neural_fusion.v11_contiguous import ContiguousFusion


def test_contiguous_path_frozen_and_student_head_only():
    torch.manual_seed(11)
    student,source=TinyLM(16,32),TinyLM(24,48)
    m=ContiguousFusion(student,source)
    x,_=fixed_eval(build_split(0,.25)[0][:4],TRAIN_TEMPLATES,3)
    m.train()
    assert not m.source_path.training
    assert not hasattr(m.source_path,"head")
    assert all(not p.requires_grad for p in m.source_path.parameters())
    before={k:v.clone() for k,v in m.source_path.state_dict().items()}
    y=m(x);y.square().mean().backward()
    assert m.bridge.weight.grad is not None
    assert m.student.head.weight.grad is not None
    assert all(p.grad is None for p in m.source_path.parameters())
    assert all(torch.equal(v,m.source_path.state_dict()[k]) for k,v in before.items())


def test_ablation_restores_even_after_exception():
    torch.manual_seed(11)
    student,source=TinyLM(16,32),TinyLM(24,48)
    m=ContiguousFusion(student,source).eval()
    x,_=fixed_eval(build_split(0,.25)[0][:4],TRAIN_TEMPLATES,3)
    intact=m(x)
    with pytest.raises(RuntimeError):
        with m.without_source():
            assert torch.equal(m(x),student(x))
            raise RuntimeError("fixture")
    assert torch.equal(m(x),intact)
