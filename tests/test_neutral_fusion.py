import torch
import pytest
from vincent.neural_fusion.neutral_fusion import graph_class,manifest
def weights(h,m):
    return {"gate_proj.weight":torch.randn(m,h),"up_proj.weight":torch.randn(m,h),"down_proj.weight":torch.randn(h,m)}
def test_neutral_graph():
    torch.manual_seed(5)
    m=manifest()
    assert m["target"]["source_backbone"] is None
    assert len(m["models"])==27 and len(m["datasets"])==29
    assert all(s["role"]=="peer_source" for s in m["models"])
    G=graph_class();g=G([("a",weights(7,11)),("b",weights(13,5)),("c",weights(4,9))],latent=8)
    x=torch.randn(4,8,requires_grad=True);y=g(x)
    (y*torch.randn_like(y)).sum().backward()
    for repo,p in zip(g.ids,g.peers):
        assert p.in_bridge.weight.grad.norm()>0 and p.out_bridge.weight.grad.norm()>0
        assert not torch.equal(y,g(x,omit=repo))
    with pytest.raises(ValueError):g(x,omit="unknown")
    with pytest.raises(ValueError):G([("a",weights(3,4)),("a",weights(3,4))])
