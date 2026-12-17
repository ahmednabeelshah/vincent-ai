"""Replay-input nullspace residual: engineering hypothesis, not retention proof."""
import torch
from torch import nn

def replay_basis(x, *, max_rank=64):
    if x.ndim!=2 or not 1<=x.shape[0]<=256 or not 2<=x.shape[1]<=4096 or not 1<=max_rank<=256:
        raise ValueError("bounded replay design")
    if x.device.type!="cpu" or not torch.isfinite(x).all():
        raise ValueError("finite CPU replay required")
    # No truncation of a non-negligible protected direction.
    _,s,vh=torch.linalg.svd(x.detach().double(),full_matrices=False)
    rank=int((s>max(float(s.max())*1e-10,1e-12)).sum())
    if not 0<rank<=max_rank or rank>=x.shape[1]:
        raise ValueError("no admitted residual subspace")
    q=vh[:rank].T.contiguous()
    residual=x.double()-((x.double()@q)@q.T)
    if float(residual.norm())>1e-8*max(1.,float(x.double().norm())):
        raise ValueError("unprotected replay direction")
    return q

class ReplayNullResidual(nn.Module):
    def __init__(self,basis,out_features,rank=4):
        super().__init__()
        if basis.ndim!=2 or not 1<=rank<=min(64,basis.shape[0]-basis.shape[1]) or not 1<=out_features<=4096:
            raise ValueError("residual shape")
        if basis.dtype!=torch.float64 or not torch.isfinite(basis).all() or not torch.allclose(basis.T@basis,torch.eye(basis.shape[1],dtype=basis.dtype),atol=1e-10,rtol=0):
            raise ValueError("orthonormal replay basis")
        self.register_buffer("basis",basis.clone())
        self.down=nn.Linear(basis.shape[0],rank,bias=False)
        self.up=nn.Linear(rank,out_features,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        if x.shape[-1]!=self.basis.shape[0] or x.device.type!="cpu":
            raise ValueError("CPU activation shape")
        z=x.double()
        projected=(z-(z@self.basis)@self.basis.T).to(x.dtype)
        return self.up(self.down(projected))
